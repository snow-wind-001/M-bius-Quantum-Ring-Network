"""Use real Qwen3 prompts and an E12 adaptive student, with external binary verdicts."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.stride_coach import Live as Native
from experiments.stride_online import DATA
from mqr.studies import stride_checkpoint
from mqr.studies.tide_coach import Coach
from mqr.studies.tide_filter import MODES
from mqr.studies.tide_student import names


class Live(Native):
    """Use an immutable E11 parent. The number passed as source is the E12 cohort member."""

    def __init__(self, seed: int, checkpoint: Path | None, output: Path, device: str,
                 mode: str = 'active', *, calibrate: bool = False):
        self.seed = seed
        self.triplet = False
        super().__init__(seed-4000, checkpoint, output, device, mode, calibrate=calibrate)

    def resume(self, checkpoint: Path | None, output: Path) -> None:
        if hasattr(self, 'coach') and not self.coach.saved:
            raise RuntimeError('Publish previous work first')
        if output.suffix != '.e12' or output.exists() or output.is_symlink() or not output.parent.is_dir():
            raise ValueError('Choose an unused .e12 file in an existing directory')
        raw = (DATA/f'stride_{self.seed-2000}_qwen_40.e11').read_bytes()
        parent, _ = stride_checkpoint.load(raw, self.parent, self.digest)
        self.coach = Coach(parent, sha256(raw).hexdigest(), self.event, self.mode,
                           checkpoint.read_bytes() if checkpoint else None)
        self.output = output

    def display(self, h: np.ndarray, q, scores: np.ndarray, named: bool) -> dict:
        return super().display(h, q, scores, self.triplet)

    def handle(self, msg: dict) -> dict:
        if isinstance(msg, dict):
            if msg.get('op') == 'verify':
                return self.coach.verify(msg['witnesses'], msg['checks'])
            if msg.get('op') == 'ask':
                self.triplet = len(names(msg['question'])) == 3
        return super().handle(msg)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, choices=range(13301, 13333), default=13301)
    p.add_argument('--mode', choices=MODES, default='active')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--calibrate', action='store_true')
    p.add_argument('--qr', action='store_true', help='Enable QR from the next complete lesson')
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    torch.set_num_threads(2)
    live = Live(args.seed, args.checkpoint, args.output, args.device, args.mode, calibrate=args.calibrate)
    if args.qr:
        live.coach.student.enable_qr()
    for line in sys.stdin:
        try:
            response = live.handle(json.loads(line))
            print(json.dumps(response, allow_nan=False), flush=True)
        except (ValueError, TypeError, KeyError, ArithmeticError, RuntimeError, OSError) as exc:
            print(json.dumps(dict(error=str(exc))), flush=True)
    s = live.coach.status()
    if s['outstanding'] or s['unsaved'] or s['staged']:
        raise SystemExit('Unpublished session discarded. Resume the last saved file.')


if __name__ == '__main__':
    main()
