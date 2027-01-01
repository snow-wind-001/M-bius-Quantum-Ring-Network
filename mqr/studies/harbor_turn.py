"""Optional protected publication in a second orthogonal coordinate system, E13."""
from __future__ import annotations

from copy import copy

import numpy as np

from mqr.studies.harbor_student import Student, identify, target
from mqr.studies.relay_student import Query
from mqr.studies.tide_student import Learner

ROUTES = ('plain', 'quarter', 'turned', 'conditional')


def turn(cue: np.ndarray, chart: int) -> np.ndarray:
    """One 512-D vector. Conditional on input, all 256 individual planes are orthogonal."""
    if cue.shape != (512,) or chart not in (0,1,2):
        raise ValueError('Expected 512-D cue and known transform')
    if chart == 0:
        return cue
    a, b = np.split(cue, 2)
    if chart == 1:
        return np.r_[-b, a]
    theta = 16.*np.roll(b, -1)
    u, v = np.cos(theta), np.sin(theta)
    return np.r_[u*a-v*b, v*a+u*b]


class Adaptive(Student):
    """Select the coordinates only when publication would fail on protected old/new keys."""

    def __init__(self, parent: Learner, mode: str = 'early', route: str = 'quarter'):
        super().__init__(parent, mode)
        if route not in ROUTES:
            raise ValueError('Unknown routing policy')
        self.route = route
        self.chart = {'plain':0,'quarter':0,'turned':1,'conditional':2}[route]
        self.choices: dict[tuple, int] = {}

    def fork(self) -> Adaptive:
        child = super().fork()
        child.choices = copy(self.choices)
        return child

    def read(self, key: tuple, q: Query) -> int:
        if key not in self.index:
            return 0
        return super().read(key, Query(turn(q.cue, self.choices[key]), q.bias, q.scale))

    def raw(self, cue: np.ndarray, chart: int) -> int:
        """Direct decoding on an unprotected wording without any binding lookup."""
        return identify(self.w @ np.r_[1.,turn(cue,chart)])

    def _release(self) -> dict:
        original = self.prompts
        attempts = []
        for chart in ([self.chart, 1-self.chart] if self.route == 'quarter' else [self.chart]):
            try:
                self.prompts = [Query(turn(q.cue, chart), q.bias, q.scale) for q in original]
                out = super()._release()
                if 'protection' in out['reasons']:
                    rows = np.stack([np.r_[1.,q.cue] for q in self.prompts])
                    proj = rows.T-self.q @ (self.q.T @ rows.T)
                    sigma = np.linalg.svd(proj,compute_uv=False)
                    residual = target(self.trial.code)-rows @ self.w.T
                    attempts.append(dict(chart=chart, singular=sigma.tolist(),
                                         error=float(np.linalg.norm(residual))))
                    continue
                if out['code']:
                    self.chart = chart
                    self.choices[self.current] = chart
                break
            finally:
                self.prompts = original
        out.update(failed=attempts, chart=self.chart if out['code'] else None)
        return out
