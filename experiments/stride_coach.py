"""Teach a local Qwen3–MQR student from externally supplied verdicts over JSON Lines."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.bridge_minicpm import token_pair
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.factor_coach import Live as Renderer
from experiments.factor_online import CACHE, inputs
from experiments.relay_language import PREFIX, SUFFIX, encode
from experiments.stride_online import predecessor
from experiments.stride_render import MULTIPLIERS
from mqr.studies.relay_language import lexemes
from mqr.studies.relay_student import Query
from mqr.studies.stride_coach import Coach
from mqr.studies.stride_student import ARMS, key


class Live(Renderer):
    """Render the learner's A/B choices and the unmodified full-vocabulary winner."""

    def __init__(self, source: int, checkpoint: Path | None, output: Path, device: str,
                 mode: str = 'qwen', *, calibrate: bool = False):
        self.event = inputs()[0]
        self.parent, self.digest = predecessor(source, self.event)
        self.mode, self.calibrate = mode, calibrate
        self.device = device
        self.resume(checkpoint, output)
        with np.load(CACHE, allow_pickle=False) as data:
            self.v, self.eps, self.ids = data['v'], float(data['eps']), data['token_ids']
        self.model, self.tokenizer = load_frozen(DEFAULT_MODEL, device)
        weight = self.model.lm_head.weight
        observed = (weight[int(self.ids[0])]-weight[int(self.ids[1])])*self.model.model.norm.weight
        if (not np.allclose(observed.cpu().numpy(), self.v, atol=2e-6, rtol=1e-5)
                or float(self.model.model.norm.variance_epsilon) != self.eps):
            raise ArithmeticError('Native output head changed')
        self.direction = self.v/(self.v @ self.v)

    def resume(self, checkpoint: Path | None, output: Path) -> None:
        """Use a new immutable path at each publication boundary."""
        if hasattr(self, 'coach') and not self.coach.saved:
            raise RuntimeError('Publish outstanding work first')
        if output.suffix != '.e11' or output.exists() or output.is_symlink() or not output.parent.is_dir():
            raise ValueError('Choose a new .e11 path in an existing directory')
        self.coach = Coach(self.parent, self.digest, self.event, self.mode,
                           checkpoint.read_bytes() if checkpoint else None)
        self.output = output

    def display(self, h: np.ndarray, q: Query, scores: np.ndarray, named: bool) -> dict:
        raw = self._render(h, q, scores)
        top = np.asarray(raw['top_token'])
        target = np.where(scores >= 0, self.ids[0], self.ids[1])
        mult = np.ones(len(scores))
        delta = scores-q.bias
        # Never use a label. Zero residuals and legacy scores are left untouched.
        for gain in MULTIPLIERS[1:] if self.calibrate and named else ():
            take = (top != target) & np.isclose(np.abs(delta), 1., atol=1e-12, rtol=0)
            if not take.any():
                break
            result = self._render(h, q, q.bias+gain*delta[take])
            if (np.asarray(result['answer']) != np.asarray(raw['answer'])[take]).any():
                raise ArithmeticError('Calibration attempted to change a binary decision')
            top[take], mult[take] = result['top_token'], gain
        return dict(raw, rendered=top.tolist(), multiplier=mult.tolist())

    @torch.inference_mode()
    def handle(self, msg: dict) -> dict:
        if not isinstance(msg, dict):
            raise ValueError('Expected a single JSON object')
        op = msg['op']
        if op == 'status':
            return self.coach.status()
        if op == 'observe':
            return self.coach.observe(msg['histories'], msg.get('teach', False))
        if op == 'feedback':
            return self.coach.feedback(msg['commitment'], msg['correct'])
        if op == 'publish':
            return self.coach.publish(self.output)
        if op == 'verify':
            from mqr.studies.stride_fold import install
            return install(self.coach, [np.asarray(x) for x in msg['witnesses']],
                           [np.asarray(x) for x in msg['checks']])
        if op != 'ask':
            raise ValueError('Unknown request')
        body = msg['question']
        if not isinstance(body, str) or not 1 <= len(body.strip()) <= 1024 or not lexemes(body):
            raise ValueError('Use a nonempty English question of at most 1024 characters')
        text = PREFIX+body.strip()+SUFFIX
        if not np.array_equal(token_pair(self.tokenizer, [text])[1], self.ids):
            raise ValueError('A/B tokenization changed')
        raw = encode(self.model, self.tokenizer, [text], self.device)
        h = raw['question'][0].astype(float)
        scale = 6*float(np.sqrt(np.mean(h*h)+self.eps))
        q = Query(raw['cue'][0], float(h @ self.v/scale), scale)
        return self.coach.ask(body.strip(), q, lambda scores: self.display(h, q, scores, key(body) is not None))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=int, required=True)
    p.add_argument('--mode', choices=ARMS, default='qwen')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--calibrate', action='store_true')
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    torch.set_num_threads(2)
    live = Live(args.source, args.checkpoint, args.output, args.device, args.mode,
                calibrate=args.calibrate)
    for line in sys.stdin:
        try:
            response = live.handle(json.loads(line))
            print(json.dumps(response, allow_nan=False), flush=True)
        except (ValueError, TypeError, KeyError, ArithmeticError, RuntimeError, OSError) as exc:
            print(json.dumps(dict(error=str(exc))), flush=True)
    state = live.coach.status()
    if state['outstanding'] or state['unsaved'] or state['staged']:
        raise SystemExit('Unpublished session discarded. Resume the last saved file.')
