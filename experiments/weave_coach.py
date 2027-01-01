"""Teach a local E9 student over JSON Lines. See analysis/weave_coach.md."""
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
from experiments.factor_coach import Live as FactorLive
from experiments.factor_online import CACHE, version
from experiments.relay_language import PREFIX, SUFFIX, encode
from mqr.studies.bridge_student import compress
from mqr.studies.relay_student import Query
from mqr.studies.weave_coach import Coach, POLICIES, resume


class Live(FactorLive):
    """Use E8's live Qwen features and full-vocabulary renderer with the E9 controller."""

    def __init__(self, checkpoint: Path, output: Path, device: str, *, base: bool = False,
                 mode: str | None = None, capacity: int | None = None, seed: int | None = None):
        if (output.suffix != ".e9" or output.exists() or output.is_symlink()
                or not output.parent.is_dir()):
            raise ValueError("Choose a new .e9 output in an existing directory")
        tag = version()
        memory = resume(checkpoint.read_bytes(), tag, base=base, mode=mode, seed=seed)
        width = memory.book.base.width
        with np.load(EVENTS, allow_pickle=False) as data:
            raw = data["event"].reshape(200, -1).astype(float)
        event = compress(raw, 200, width, .35).reshape(2, 100, width)
        self.coach = Coach(memory, event, tag, capacity=capacity)
        self.output, self.device = output, device
        self.question: str | None = None
        with np.load(CACHE, allow_pickle=False) as data:
            self.v, self.eps, self.ids = data["v"], float(data["eps"]), data["token_ids"]
        self.model, self.tokenizer = load_frozen(DEFAULT_MODEL, device)
        head = self.model.lm_head.weight
        observed = (head[int(self.ids[0])]-head[int(self.ids[1])])*self.model.model.norm.weight
        if (not np.allclose(observed.cpu().numpy(), self.v, atol=2e-6, rtol=1e-5)
                or float(self.model.model.norm.variance_epsilon) != self.eps):
            raise ValueError("Native output head and E8 feature bank disagree")
        self.direction = self.v/(self.v @ self.v)

    @torch.inference_mode()
    def handle(self, msg: dict) -> dict:
        """Consume one command. Nothing commits until the A/B output is verified."""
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
            if "commitment" in msg and not isinstance(msg["commitment"], str):
                raise ValueError("Supply the current commitment string")
            return self.coach.feedback(msg["correct"], commitment=msg.get("commitment"))
        if op == "publish":
            return self.coach.publish(self.output)
        if op not in ("act", "predict"):
            raise ValueError("Unknown operation")
        prompt = msg["question"]
        if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 1024:
            raise ValueError("Use an English question of 1 to 1024 characters")
        prompt = prompt.strip()
        teach = op == "act"
        if teach:
            trial = self.coach.trial
            if trial is None or trial.pending is not None or trial.result is not None:
                raise RuntimeError("Open a lesson and settle outstanding actions first")
            if self.question is not None and (len(trial.rows) < 5) != (prompt == self.question):
                raise ValueError("Use five identical questions and a sixth paraphrase")
        text = PREFIX + prompt + SUFFIX
        if not np.array_equal(token_pair(self.tokenizer, [text])[1], self.ids):
            raise ValueError("Question changed A/B tokenization")
        encoded = encode(self.model, self.tokenizer, [text], self.device)
        hidden = encoded["question"][0].astype(float)
        scale = float(6*np.sqrt(np.mean(hidden*hidden)+self.eps))
        q = Query(encoded["cue"][0], float(hidden @ self.v/scale), scale)
        response = {}

        def verify(scores: np.ndarray) -> None:
            response.update(self._render(hidden, q, scores))

        _, requested = self.coach.action(msg["histories"], q, teach=teach, text=prompt, verify=verify)
        if teach and self.question is None:
            self.question = prompt
        return dict(response, requested=requested, commitment=self.coach.commitment if teach else None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--base", type=Path, help="E8 Book (.bin or .e8)")
    source.add_argument("--checkpoint", type=Path, help="E9 boundary (.e9)")
    parser.add_argument("--output", type=Path, required=True, help="New .e9 output")
    parser.add_argument("--mode", choices=POLICIES, help="Default watch on E8 import")
    parser.add_argument("--seed", type=int, help="Default 9801 on E8 import")
    parser.add_argument("--capacity", type=int, help="Only raise the pair limit, up to 128")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        live = Live(args.checkpoint or args.base, args.output, args.device,
                    base=args.base is not None, mode=args.mode, seed=args.seed,
                    capacity=args.capacity)
    except (ValueError, OSError, RuntimeError, ArithmeticError) as exc:
        parser.error(str(exc))
    for line in sys.stdin:
        try:
            reply = live.handle(json.loads(line))
        except (ValueError, TypeError, KeyError, RuntimeError, ArithmeticError, OSError) as exc:
            reply = dict(error=str(exc))
        print(json.dumps(reply, allow_nan=False), flush=True)
    if live.coach.status()["sync_pending"]:
        raise SystemExit("Output visible but directory sync pending. Verify this boundary before use.")
    if live.coach.trial is not None:
        raise SystemExit("Unpublished lesson discarded. Last published checkpoint unchanged.")


if __name__ == "__main__":
    main()
