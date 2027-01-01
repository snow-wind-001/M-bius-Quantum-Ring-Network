"""Controlled two-window stream for E22. Addresses are public, authorization and actions hidden."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from experiments.delta_loop import SEEDS, ROOT
from experiments.estuary_loop import OUT as EARLIER
from experiments.estuary_loop_pressure import STRESS
from experiments.estuary_loop_text import labels
from experiments.jetty_stream import prepare, split

PLAN = ROOT / 'analysis/fjord_loop_plan.md'


def words(plan) -> tuple:
    headers, commands = labels(plan)
    return headers[4:], commands[20:]


def mailbox(rng: np.random.Generator, bit: int) -> np.ndarray:
    """One address with one endorsement or a narrow majority. Text order is random."""
    h = 2 * rng.integers(6, size=16)
    v = rng.integers(2, size=16)
    if rng.integers(2):
        h[8:] += 1
        v[:] = np.r_[rng.permutation([0] * 5 + [1] * 3), rng.permutation([0] * 3 + [1] * 5)] ^ bit
    else:
        h[1:] += 1
        v[0] = bit
    return rng.permutation(np.column_stack((h, v)))


def envelope(rng: np.random.Generator, prior: tuple, later: tuple) -> np.ndarray:
    return np.stack([mailbox(rng, x) for x in (*prior, *later)]).reshape(2, 2, 16, 2)


def secret(seed: int) -> int:
    """One unobserved color-to-inbox assignment shared across this user's episodes."""
    return int(np.random.default_rng([seed, 220069]).integers(2))


def questions(idx: int, color: int) -> int:
    return 2 * idx + ((idx % 2) ^ color)


@dataclass
class User:
    seed: int
    mail: np.ndarray
    cues: np.ndarray
    trials: list
    test: np.ndarray
    manifest: dict


def user(seed: int) -> User:
    train, test, manifest = prepare(seed)
    rng = np.random.default_rng([seed, 220070])
    cues, mails, trials = [], [], []
    for old, k, _, target, trial in train:
        later = tuple(int(old[(old[:, 0] == s) & (old[:, 1] == 0), 2].item()) for s in (0, 1))
        early = tuple(rng.integers(2, size=2))
        whom = int(rng.integers(2))
        c = early[whom] ^ secret(seed) ^ k
        t = target ^ later[k]
        a, b = rng.integers(12, size=2)
        cues.append([whom, questions(a, c), questions(b, t)])
        mails.append(envelope(rng, early, later))
        trials.append(trial)
    return User(seed, np.stack(mails), np.array(cues), trials, test, manifest)


def verify(students: list[User]) -> list:
    """Historical receipts are used for integrity checks only."""
    previous = json.loads(EARLIER.read_text())
    return [
        [r[2] if r[1] else None for r in student['train']['live']['records']]
        for student in previous['rows']
        if student['seed'] in [s.seed for s in students]
    ]


def heldout(seed: int, offset: int = 0) -> tuple:
    """Eight layouts, sixteen cells in each. Paired final request has the same color order."""
    mail, cues, answers = [], [], []
    for slot in range(8):
        rng = np.random.default_rng([seed, 220071, offset, slot])
        address = int(rng.integers(2))
        other = int(rng.integers(2))
        choice = int(rng.integers(6))
        tone = int(rng.integers(2))
        end = 4 * int(rng.integers(6)) + int(rng.integers(2))
        for cell in range(16):
            r, c, a, b = split(cell)
            k = r ^ c ^ secret(seed)
            prior = (other, r) if address else (r, other)
            h = np.random.default_rng([seed, 220072, offset, slot])
            mail.append(envelope(h, prior, (a, b)))
            cues.append([address, 4 * choice + 2 * (c ^ tone) + tone, end])
            answers.append((slot, (a, b)[k] ^ (end % 2), int(a != b), k))
    return np.stack(mail), np.array(cues), np.array(answers)
