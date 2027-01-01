"""Teach a local E8 Book over JSON Lines. See analysis/factor_coach.md."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.bridge_minicpm import token_pair
from experiments.bridge_online import CACHE as EVENTS
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.compose_coach import version as base_version
from experiments.factor_online import CACHE, version
from experiments.relay_language import PREFIX, SUFFIX, encode
from mqr.studies.bridge_board import CANDIDATES
from mqr.studies.bridge_student import compress
from mqr.studies.factor_coach import Coach, resume
from mqr.studies.relay_student import Query


class Live:
    """Score arbitrary visible questions with the frozen encoder and native vocabulary."""

    def __init__(self, checkpoint: Path, output: Path, device: str, *, base: bool = False,
                 capacity: int | None = None, seed: int = 8801):
        if output.suffix != ".e8" or output.exists() or output.is_symlink() or not output.parent.is_dir():
            raise ValueError("Choose a new .e8 file in an existing directory")
        tag = version()
        book = resume(checkpoint.read_bytes(), tag, base_version=base_version() if base else None)
        with np.load(EVENTS, allow_pickle=False) as data:
            raw = data["event"].reshape(200, -1).astype(float)
        event = compress(raw, 200, book.base.width, .35).reshape(2, 100, book.base.width)
        self.coach = Coach(book, event, tag, capacity=capacity, seed=seed)
        self.output, self.device = output, device
        self.question: str | None = None
        # The cache supplies head metadata only. Live questions never use a task list.
        with np.load(CACHE, allow_pickle=False) as data:
            self.v, self.eps, self.ids = data["v"], float(data["eps"]), data["token_ids"]
        self.model, self.tokenizer = load_frozen(DEFAULT_MODEL, device)
        w = self.model.lm_head.weight
        observed = (w[int(self.ids[0])]-w[int(self.ids[1])])*self.model.model.norm.weight
        if (not np.allclose(observed.cpu().numpy(), self.v, atol=2e-6, rtol=1e-5)
                or float(self.model.model.norm.variance_epsilon) != self.eps):
            raise ValueError("Native output head does not match the E8 encoder")
        self.direction = self.v/(self.v @ self.v)

    def _render(self, h: np.ndarray, q: Query, scores: np.ndarray) -> dict:
        delta = q.scale*(scores-q.bias)
        hidden = torch.as_tensor(h[None, :]+delta[:, None]*self.direction,
                                 device=self.device, dtype=torch.float32)
        logits = self.model.lm_head(self.model.model.norm(hidden))
        if not torch.isfinite(logits).all():
            raise ArithmeticError("Nonfinite native vocabulary scores")
        positive = (logits[:, int(self.ids[0])] >= logits[:, int(self.ids[1])]).cpu().numpy()
        if not np.array_equal(positive, scores >= 0):
            raise ArithmeticError("Native choices differ from the proposed actions")
        return dict(answer=["A" if v else "B" for v in positive],
                    point=[CANDIDATES[int(not v)] for v in positive],
                    top_token=logits.argmax(-1).tolist())

    @torch.inference_mode()
    def handle(self, msg: dict) -> dict:
        """Consume one command and return exactly one response."""
        if not isinstance(msg, dict):
            raise ValueError("Expected a JSON object")
        op = msg["op"]
        if op == "status":
            return self.coach.status()
        if op == "begin":
            status = self.coach.begin()
            self.question = None
            return status
        if op == "feedback":
            return self.coach.feedback(msg["correct"])
        if op == "publish":
            return self.coach.publish(self.output)
        if op not in ("predict", "act"):
            raise ValueError("Unknown operation")
        prompt = msg["question"]
        if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 1024:
            raise ValueError("Supply an English binary question of 1 to 1024 characters")
        prompt = prompt.strip()
        teaching = op == "act"
        if teaching:
            trial = self.coach.trial
            if trial is None or trial.pending is not None or trial.result is not None:
                raise RuntimeError("Open a lesson and settle any pending actions first")
            if self.question is not None and (len(trial.windows) < 3) != (self.question == prompt):
                raise ValueError("Use the identical question three times, then a new paraphrase")
        text = PREFIX+prompt+SUFFIX
        if not np.array_equal(token_pair(self.tokenizer, [text])[1], self.ids):
            raise ValueError("Question changed the A/B tokenization")
        raw = encode(self.model, self.tokenizer, [text], self.device)
        h = raw["question"][0].astype(float)
        scale = float(6*np.sqrt(np.mean(h*h)+self.eps))
        q = Query(raw["cue"][0], float(h @ self.v/scale), scale)
        result = {}

        def verify(scores: np.ndarray) -> None:
            result.update(self._render(h, q, scores))

        _, requested = self.coach.action(msg["histories"], q, teach=teaching, verify=verify)
        if teaching and self.question is None:
            self.question = prompt
        return dict(result, requested=requested)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="E8 Book (.bin or .e8)")
    source.add_argument("--base", type=Path, help="Frozen E7 base (.bin or .e7)")
    parser.add_argument("--output", type=Path, required=True, help="New .e8 output file")
    parser.add_argument("--capacity", type=int, help="Explicit larger limit on stored pairs of cues")
    parser.add_argument("--seed", type=int, default=8801)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        live = Live(args.checkpoint or args.base, args.output, args.device,
                    base=args.base is not None, capacity=args.capacity, seed=args.seed)
    except (ValueError, OSError, RuntimeError, ArithmeticError) as exc:
        parser.error(str(exc))
    for line in sys.stdin:
        try:
            reply = live.handle(json.loads(line))
        except (ValueError, TypeError, KeyError, RuntimeError, ArithmeticError, OSError) as exc:
            reply = dict(error=str(exc))
        print(json.dumps(reply, allow_nan=False), flush=True)
    if live.coach.trial is not None:
        raise SystemExit("Unpublished lesson discarded at EOF. Last published checkpoint unchanged.")


if __name__ == "__main__":
    main()
