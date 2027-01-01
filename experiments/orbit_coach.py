"""JSON-lines Qwen3 teacher interface for a late question and an unmodified predecessor."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.bridge_minicpm import token_pair
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.factor_coach import Live as Renderer
from experiments.factor_online import CACHE, inputs, version
from experiments.relay_language import PREFIX, SUFFIX, encode
from mqr.studies.orbit_coach import Coach
from mqr.studies.relay_student import Query
from mqr.studies.weave_checkpoint import load
from mqr.studies.weave_named import Named


class Live(Renderer):
    """Native query embedding, answer verification and serving from a paid E10 boundary."""

    def __init__(self, source: Path, checkpoint: Path | None, output: Path, device: str):
        if output.suffix != '.e10' or output.exists() or output.is_symlink() or not output.parent.is_dir():
            raise ValueError('Choose a new .e10 file in an existing directory')
        payload = source.read_bytes()
        parent = load(payload, version())
        if not isinstance(parent, Named):
            raise ValueError('Use a named E9b student')
        self.coach = Coach(parent, hashlib.sha256(payload).hexdigest(), inputs()[0],
                           checkpoint.read_bytes() if checkpoint else None)
        self.output, self.device = output, device
        with np.load(CACHE, allow_pickle=False) as data:
            self.v, self.eps, self.ids = data['v'], float(data['eps']), data['token_ids']
        self.model, self.tokenizer = load_frozen(DEFAULT_MODEL, device)
        head = self.model.lm_head.weight
        observed = (head[int(self.ids[0])]-head[int(self.ids[1])])*self.model.model.norm.weight
        if (not np.allclose(observed.cpu().numpy(), self.v, atol=2e-6, rtol=1e-5)
                or float(self.model.model.norm.variance_epsilon) != self.eps):
            raise ArithmeticError('Native output head changed')
        self.direction = self.v/(self.v @ self.v)

    @torch.inference_mode()
    def handle(self, msg: dict) -> dict:
        if not isinstance(msg, dict):
            raise ValueError('Supply a single JSON object')
        op = msg['op']
        if op == 'status':
            return self.coach.status()
        if op == 'begin':
            return self.coach.begin()
        if op == 'observe':
            return self.coach.observe(msg['histories'], msg.get('teach', False))
        if op == 'feedback':
            return self.coach.feedback(msg['commitment'], msg['correct'])
        if op == 'publish':
            return self.coach.publish(self.output)
        if op != 'ask':
            raise ValueError('Unknown request')
        body = msg['question']
        if not isinstance(body, str) or not 1 <= len(body.strip()) <= 1024:
            raise ValueError('Use a nonempty English question of at most 1024 characters')
        text = PREFIX+body.strip()+SUFFIX
        if not np.array_equal(token_pair(self.tokenizer, [text])[1], self.ids):
            raise ValueError('A/B tokenization changed')
        raw = encode(self.model, self.tokenizer, [text], self.device)
        h = raw['question'][0].astype(float)
        scale = 6*float(np.sqrt(np.mean(h*h)+self.eps))
        q = Query(raw['cue'][0], float(h @ self.v/scale), scale)
        return self.coach.ask(body.strip(), q, lambda scores: self._render(h, q, scores))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    live = Live(args.source, args.checkpoint, args.output, args.device)
    for line in sys.stdin:
        try:
            result = live.handle(json.loads(line))
        except (ValueError, TypeError, KeyError, ArithmeticError, RuntimeError, OSError) as exc:
            result = dict(error=str(exc))
        print(json.dumps(result, allow_nan=False), flush=True)
    if live.coach.trial is not None:
        raise SystemExit('Unpublished lesson discarded. The source is unchanged.')


if __name__ == '__main__':
    main()
