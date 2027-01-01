"""Distinguish bijective revisions from overwrites by learning a whole response map."""
from __future__ import annotations

import numpy as np

from mqr.studies.tidal_loop import Revision, close, encode, unit
from mqr.studies.tidal_words import WORDS
from mqr.studies.tidal_new import CATALOG

ITEMS = WORDS + tuple(sorted(set(CATALOG)-set(WORDS)))
KEY = {w: i for i, w in enumerate(ITEMS)}
MAP = np.array(((0, 1), (1, 0), (0, 0), (1, 1)))
REVERSE = {tuple(m): i for i, m in enumerate(MAP)}
ARMS = ('inject', 'explicit', 'outer', 'cue', 'frozen', 'blind', 'protect', 'oracle')


def representation(data: dict, mode: str) -> tuple:
    """Generate a label-free prior and a positive kernel on single utterances."""
    if mode not in ARMS:
        raise ValueError(mode)
    n = len(ITEMS)
    raw = data['diagnostic']
    semantic = np.tanh((raw[:n]-raw[n:].mean(0))/2.)
    belief = semantic.reshape(-1, 2, 7).mean(1)
    v = belief[:, :4]
    fixed, change, black = belief[:, 4:].T
    hint = np.stack((-fixed-change, -fixed+change, fixed-black, fixed+black), 1)
    prior = .35*v + .2*hint
    cue = unit(np.c_[semantic, .5*np.ones(n)])
    u = data['neutral'].astype(float)
    neutral = unit(u[:n, 0]-u[n:, 0].mean(0))
    if mode in ('cue', 'frozen'):
        feat = cue
    elif mode == 'outer':
        feat = np.c_[cue, .6*neutral]
    else:
        y = data['explicit' if mode=='explicit' else 'inject'].astype(float)
        dx = y-u
        response = unit(dx[:n]-dx[n:].mean(0)).reshape(n, -1)
        hidden = np.c_[neutral, response]/np.sqrt(3.)
        feat = np.c_[cue, .6*hidden]
        if mode == 'blind':
            feat = hidden
            prior = np.zeros_like(prior)
    return unit(feat), prior


class Semantic(Revision):
    """Ridge regression with a private correction for a complete certified truth table."""

    def __init__(self, data: tuple, mode: str):
        self.x, self.prior = data
        self.mode = mode
        self.w = np.zeros((self.x.shape[1], 4))
        self.pending, self.known, self.buffer, self.log = None, {}, [], []
        self.evaluate()

    def evaluate(self) -> None:
        self.logits = self.prior+self.x @ self.w
        for k, i in self.known:
            if (k, 1-i) in self.known:
                op = REVERSE[self.known[k, 0], self.known[k, 1]]
                self.logits[k] = np.eye(4)[op]
        utility = self.logits.copy()
        if self.mode == 'protect':
            utility[:, 2:] -= .24
        if self.mode == 'oracle':
            utility[:, 2:] = -np.inf
        self.scores = MAP[utility.argmax(1)].astype(float)*2-1
        for k, v in self.known.items():
            self.scores[k] = v*2-1

    def update(self) -> None:
        if self.pending is not None:
            raise ValueError('Pending verdict')
        before = self.scores
        old = self.known
        full, rest = close(old, self.buffer)
        keys = sorted(k for k, i in full if i == 0 and (k, 1) in full)
        labels = [REVERSE[full[k, 0], full[k, 1]] for k in keys]
        w = self.w
        if keys and self.mode != 'frozen':
            x = self.x[keys]
            y = np.eye(4)[labels]-.25-self.prior[keys]
            w = x.T @ np.linalg.solve(x @ x.T+.4*np.eye(len(x)), y)
        if not np.isfinite(w).all():
            raise ArithmeticError('Invalid update')
        step = float(np.linalg.norm(w-self.w))
        self.known, self.buffer, self.w = full, rest, w
        self.evaluate()
        if any(self.scores[k] != before[k] for k in old):
            raise ArithmeticError('A committed behavior changed')
        self.log.append(dict(known=len(full), maps=len(keys), pending=len(rest), step=step))
