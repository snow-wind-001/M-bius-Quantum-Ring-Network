"""Line-oriented Qwen3 teaching interface. See docs/MQR-E7-online.md for the protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.compose_online import CACHE, ROOT, inputs
from experiments.relay_language import PREFIX, SUFFIX, encode
from mqr.studies.bridge_board import CANDIDATES
from mqr.studies.compose_coach import Coach, resume
from mqr.studies.compose_portable import Portable, Reserve
from mqr.studies.relay_student import Query


def version() -> str:
    return hashlib.sha256(CACHE.read_bytes()+(ROOT/'.external/bridge_qwen.npz').read_bytes()).hexdigest()


class Live:
    def __init__(self, checkpoint: Path | None, output: Path, device: str,
                 review_conflicts: bool = False):
        self.output, self.device = output, device
        self.event, _ = inputs()
        tag = version()
        if checkpoint:
            student = resume(checkpoint.read_bytes(), tag, review_conflicts=review_conflicts)
        else:
            student = Reserve() if review_conflicts else Portable()
        self.coach = Coach(student, self.event, tag)
        self.model, self.tokenizer = load_frozen(DEFAULT_MODEL, device)
        with np.load(CACHE, allow_pickle=False) as d:
            self.v, self.eps, self.ids = d['v'], float(d['eps']), d['token_ids']
        self.direction = self.v/(self.v @ self.v)
        w = self.model.lm_head.weight
        live_v = (w[int(self.ids[0])]-w[int(self.ids[1])])*self.model.model.norm.weight
        np.testing.assert_allclose(live_v.cpu().numpy(), self.v, atol=2e-6, rtol=1e-5)

    @torch.inference_mode()
    def handle(self, msg: dict) -> dict:
        op = msg['op']
        if op == 'begin':
            self.coach.begin()
            return dict(lesson='open')
        if op == 'feedback':
            return self.coach.feedback(msg['correct'])
        if op == 'publish':
            return self.coach.publish(self.output)
        if op not in ('predict', 'act'):
            raise ValueError('Unknown operation')
        prompt = msg['question'].strip()
        if not prompt or len(prompt) > 1024:
            raise ValueError('Supply an English binary question of 1..1024 characters')
        text = PREFIX + prompt + SUFFIX
        raw = encode(self.model, self.tokenizer, [text], self.device)
        h = raw['question'][0].astype(float)
        scale = float(6*np.sqrt(np.mean(h**2)+self.eps))
        q = Query(raw['cue'][0], float(h @ self.v/scale), scale)
        scores, requested = self.coach.action(msg['histories'], q, teach=op == 'act')
        change = scale*(scores-q.bias)
        vec = h[None, :]+change[:, None]*self.direction
        state = torch.as_tensor(vec, device=self.device, dtype=torch.float32)
        logits = self.model.lm_head(self.model.model.norm(state))
        top = logits.argmax(-1).tolist()
        positive = (logits[:, int(self.ids[0])] >= logits[:, int(self.ids[1])]).cpu().numpy()
        if not np.array_equal(positive, scores >= 0):
            raise ArithmeticError('Native and requested choices differed')
        return dict(answer=['A' if v else 'B' for v in positive],
                    point=[CANDIDATES[int(not v)] for v in positive],
                    top_token=top, requested=requested)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--review-conflicts', action='store_true',
                        help='Request all outcomes in the next window after conflicting evidence')
    args = parser.parse_args()
    if args.output.suffix != '.e7' or args.output.exists():
        parser.error('Choose a new .e7 output file')
    live = Live(args.checkpoint, args.output, args.device, args.review_conflicts)
    for line in sys.stdin:
        try:
            out = live.handle(json.loads(line))
        except (ValueError, KeyError, TypeError, RuntimeError, AttributeError) as exc:
            out = dict(error=str(exc))
        print(json.dumps(out, allow_nan=False), flush=True)
    if live.coach.trial is not None:
        raise SystemExit('Unpublished lesson left in memory. The last completed checkpoint is unchanged.')


if __name__ == '__main__':
    main()
