"""E44. A value-of-information intervention on the second paid comparison only."""
from __future__ import annotations

import random

import numpy as np

from mqr.studies.crossing42_compact import Compact
from mqr.studies.crossing42_student import L, R, gain, probability, require
from mqr.studies.tide43_short import Parallel, Reset, ShortRecall


def meaning_gain(gaps: np.ndarray, post: np.ndarray) -> np.ndarray:
    """Bayes gain in correct meaning decisions, before the common smoothing.

    gaps is [pairs,3]. post is the [6] probability vector ordered by sign,
    then meaning. The learner sees neither the true meaning nor the answers.
    """
    require(gaps.ndim == 2 and gaps.shape[1] == 3 and np.isfinite(gaps).all()
            and post.shape == (6,) and np.isfinite(post).all() and post.min() >= 0
            and abs(post.sum()-1.) < 1.e-9, 'invalid hypothesis weights or menu')
    joint = probability(gaps)*post
    yes = joint[:, :3]+joint[:, 3:]
    prior = post[:3]+post[3:]
    value = yes.max(1)+(prior-yes).max(1)-prior.max()
    return np.maximum(value, 0.)


def candidate(gaps: np.ndarray, post: np.ndarray) -> tuple[int, float]:
    """Select using expected correct meaning plus 0.10 per nat of joint information."""
    scores = meaning_gain(gaps, post)+.10*gain(gaps, post)
    k = int(scores.round(10).argmax())
    return k, float(scores[k])


class Question:
    """Keep the bill, posterior updates and stopping rule of the E43 short learner."""

    question: str
    random_order: tuple[int, ...]

    def choose(self, x: np.ndarray, pts: list, review: int | None = None) -> tuple:
        if review is not None or self.active is None or len(self.cards) != 1 or self.question == 'joint':
            return super().choose(x, pts, review)
        require(x.shape == (16, 3) and np.isfinite(x).all() and len(set(pts)) == len(pts) == 16
                and self.count < 16, 'invalid second question')
        gaps = x[R]-x[L]
        if self.question == 'random':
            k = self.random_order[len(self.aliases)]
            score = float(gain(gaps, self.post)[k])
        else:
            k, score = candidate(gaps, self.post)
        self.count += 1
        a, b = int(L[k]), int(R[k])
        margin = float(gaps[k]@self.p)
        bit = int(margin > 1.e-12 or (abs(margin) <= 1.e-12 and pts[b] < pts[a]))
        return [a, b], bit, True, score


class Archive(Question, ShortRecall):
    """Forward transfer reads the sealed archive. Old lesson outputs stay fixed."""


class Table(Question, Parallel):
    """Use addressable memory and three forward learners to test the compact path."""


class Fresh(Question, Reset):
    """Start with the same second-query rule and no inherited information."""


def actor(mode: str, direct: bool = False, seed: int | None = None) -> Compact:
    """New learner. The name, scenario and teacher are never passed to the query rule."""
    require(mode in ('target', 'joint', 'random', 'solo'), 'unknown policy')
    if mode == 'solo':
        student = Fresh('solo', direct=direct)
    else:
        student = Table(direct=True) if direct else Archive()
        # Adjoint/Recall.begin read the actual archives independently of this flag.
        # Compact.verify/recall freeze the old readouts, including on actual revisits.
        student.policy = 'solo'
    student.question = 'target' if mode == 'solo' else mode
    if mode == 'random':
        require(type(seed) is int, 'random policy needs an independent schedule')
        student.random_order = tuple(random.Random(f'quay44/{seed}/{i}').randrange(120)
                                     for i in range(9))
    return student
