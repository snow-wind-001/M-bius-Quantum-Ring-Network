"""Correct cumulative low-rank targets while retaining the original E24 acceptance gate."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import torch

from experiments.lagoon_fold import DATA, OUT, ROOT, Engine, END, STEP
from mqr.studies.sound_lora import Retained

PLAN = ROOT / 'analysis/lagoon_rescue_plan.md'
ORIGINAL = OUT / 'lagoon_fold.json'
RESULT = OUT / 'lagoon_rescue.json'


def corrected(state: Retained, x: torch.Tensor, goal: torch.Tensor) -> Retained:
    """Fit a target relative to the unedited residual, not a fresh positive increment."""
    return state.proposal(x, goal.double() - x.double() @ state.right.T, protect=True)


def ridge(state: Retained, x: torch.Tensor, goal: torch.Tensor) -> Retained:
    """Solve a joint ridge regression after projecting off original language anchors."""
    u = x.double()
    for _ in range(2):
        u = u - (u @ state.basis.T) @ state.basis
    gram = u @ u.T
    amount = 0.01 * gram.diagonal().mean()
    gram.diagonal().add_(amount)
    right = torch.linalg.solve(gram, goal.double()).T @ u
    return Retained(right, state.basis, state.coefficient_bound, state.remainder_bound)


def native_step(
    gaps: torch.Tensor, slope: torch.Tensor, rms: torch.Tensor, margin: float = 0.1
) -> torch.Tensor:
    """Per row enforce every non-target competitor. Its self-entry has infinite slope."""
    if gaps.shape != slope.shape or rms.shape != (len(gaps),) or not (slope > 0).all() or margin <= 0:
        raise ValueError('Invalid full-vocabulary constraints')
    return ((gaps + margin) / slope).amax(1).clamp_min(0.0) * rms


class Rescue(Engine):
    def __init__(self, device: str):
        super().__init__(device)
        h = self.head.weight
        a = (h @ (self.norm.weight[:, None] * self.left)).T
        p = torch.arange(8, device=device)
        self.slope = a[p, self.digits, None] - a
        self.slope[p, self.digits] = torch.inf
        self.stats = []
        if not (self.slope > 0).all():
            raise ArithmeticError('A competing token cannot be separated along the chosen direction')

    def proposal(self, state: Retained, idx: list[int], labels: list[int], method: str) -> Retained:
        ids = idx + [i + STEP for i in idx]
        y = labels * 2
        raw = self.z[ids]
        scores = self.head(self.norm(raw))
        p = torch.arange(len(ids), device=self.x.device)
        digits = [self.digits[j] for j in y]
        gaps = scores - scores[p, digits, None]
        rms = raw.square().mean(1).sqrt()
        if method == 'protected':
            unit = (self.head.weight[digits] * self.norm.weight).norm(dim=1)
            scale = (gaps.max(1).values + 10.0) * rms / unit
        else:
            rms = (raw.square().mean(1) + self.norm.variance_epsilon).sqrt()
            scale = native_step(gaps, self.slope[y], rms)
        goal = raw.new_zeros(len(ids), 8)
        goal[p, y] = scale
        x = self.x[ids]
        self.xx.append(x)
        self.yy.append(goal)
        total_x = torch.cat(self.xx)
        total_y = torch.cat(self.yy)
        result = ridge(state, total_x, total_y) if method == 'ridge' else corrected(state, x, goal)
        err = (total_x.double() @ result.right.T - total_y.double()).abs().max()
        self.stats.append(
            dict(
                norm=float(result.right.norm()),
                alignment=float(err),
                anchor=float((self.x[END : END + 16].double() @ result.right.T).abs().max()),
            )
        )
        return result

    def run(self, seed: int, record: dict, method: str) -> dict:
        self.xx, self.yy, self.stats = [], [], []
        out = super().run(seed, record, method)
        out['stats'] = self.stats
        return out


@torch.no_grad()
def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(24800)
    start = perf_counter()
    data = json.loads(DATA.read_text())['rows']
    engine = Rescue('cuda')
    print('loaded', perf_counter() - start, float(engine.slope.min()), flush=True)
    rows = {}
    for i in range(24501, 24509):
        rows[i] = {
            key: engine.run(i, data[str(i)]['semantic'], method)
            for key, method in [('aligned', 'protected'), ('margin', 'margin'), ('ridge', 'ridge')]
        }
        print(
            i,
            [(k, v['curve'][-1]['fit'], v['curve'][-1]['check']['kl']) for k, v in rows[i].items()],
            flush=True,
        )
    result = dict(
        inputs={p.name: sha256(p.read_bytes()).hexdigest() for p in (DATA, ORIGINAL, PLAN)},
        rows=rows,
        seconds=perf_counter() - start,
        minimum_slope=float(engine.slope.min()),
        torch=str(torch.__version__),
        peak=torch.cuda.max_memory_allocated(),
    )
    RESULT.write_text(json.dumps(result, allow_nan=False, indent=1) + '\n')


if __name__ == '__main__':
    main()
