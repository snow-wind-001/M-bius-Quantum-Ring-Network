"""E8 finite-channel delayed writing with actual frozen Qwen3 residuals."""
from __future__ import annotations

from itertools import product

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mqr.go import BLACK, GoBoard
from mqr.studies.bridge_board import CANDIDATES
from mqr.studies.relay_feedback import WIDTH, Engine, advance, basis

ARMS = ('live', 'blind', 'local', 'wide')
INTERVENTIONS = ('cut', 'constant', 'swap')
QUESTION = ('10x10 Go. If Black opened at A1, was White’s first move in rows 6 to 10? '
            'If Black opened at K10, was White’s first move in columns F G H J K? '
            'Answer A for yes or B for no. Answer:')
CAP = .10


def target(rows: np.ndarray) -> np.ndarray:
    """Evaluator-only truth. A1 selects height, K10 selects horizontal position."""
    if not np.isin(rows[:, 0], (0, 99)).all():
        raise ValueError('Invalid context')
    white = rows[:, 1]
    return 2*np.where(rows[:, 0] == 0, white >= 50, white % 10 >= 5).astype(int)-1


def board_of(row: np.ndarray) -> GoBoard:
    board = GoBoard(10)
    for p in row.tolist():
        if board.play(p).captures:
            raise ArithmeticError('Capture in a memory question')
    return board


def quartet(w: int, extra: int, rng: np.random.Generator) -> np.ndarray:
    """Four orderings, a common legal suffix, identical positions and action masks."""
    if extra % 2 or extra < 0:
        raise ValueError('An even delay is required')
    prefix = np.asarray([(b, a, 99-b, 99-a) for b, a in product((0, 99), (w, 99-w))])
    # A suffix prefix can put a reserved response in atari on a future ply.
    # Resample the entire suffix in that case, never the initial white pair.
    for attempt in range(64):
        ref = board_of(prefix[0])
        for _ in range(extra):
            for p in rng.permutation(100).tolist():
                if p in CANDIDATES or not ref.is_legal(p):
                    continue
                trial = ref.copy()
                if trial.play(p).captures or any(not trial.is_legal(c) or trial.copy().play(c).captures
                                                for c in CANDIDATES):
                    continue
                ref = trial
                break
            else:
                break
        else:
            break
    else:
        raise RuntimeError('No complete legal suffix')
    suffix = np.array(ref.move_history[4:], dtype=int)
    rows = np.column_stack((prefix, np.tile(suffix, (4, 1))))
    fixed = ref.position_key(), ref.legal_moves()
    for row in rows:
        board = board_of(row)
        if (board.position_key(), board.legal_moves()) != fixed:
            raise RuntimeError('Different legal masks')
        for c in CANDIDATES:
            if board.copy().play(c).captures:
                raise RuntimeError('Invalid answer branch')
    return rows


def material(seed: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Four shuffled repetitions of 128 histories, and 48 unseen-coordinate histories."""
    rng = np.random.default_rng([seed, 812])
    pools = [rng.permutation([w for w in range(1, 50) if w != 4 and (w % 10 >= 5) == side])
             for side in (False, True)]
    bank = np.stack([[quartet(int(w), 2, rng) for w in pool[:16]] for pool in pools])
    test = np.vstack([quartet(int(w), 14, rng) for pool in pools for w in pool[16:22]])
    train = []
    for _ in range(4):
        order = np.stack([rng.permutation(16) for _ in pools])
        for t in range(0, 16, 2):
            block = bank[np.arange(2)[:, None], order[:, t:t+2]].reshape(16, -1)
            train.append(block[rng.permutation(16)])
    return train, test[rng.permutation(len(test))]


def commit(rows: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Play the selected black answer for each row and return only binary correctness."""
    if actions.shape != (len(rows),) or not np.isin(actions, (-1, 1)).all():
        raise ValueError('Expected signed actions')
    actual = []
    for row, choice in zip(rows, actions):
        game = board_of(row)
        move = game.play(CANDIDATES[int(choice < 0)])
        if move.player != BLACK or move.captures:
            raise RuntimeError('Invalid black answer')
        actual.append(1 if move.action == CANDIDATES[0] else -1)
    return np.asarray(actual) == target(rows)


class Dictionary:
    """Label-free calibration on the public vocabulary, no train/test observations."""

    def __init__(self, engine: Engine):
        self.engine = engine
        self.mean, self.p, self.gain = basis(engine.zero[100:], WIDTH, .45)
        self.values = F.normalize(((engine.zero-self.mean) @ self.p)*self.gain)
        self.context = engine.write(engine.zero[:100])
        keys = self.context[[0, 99]]
        self.context = F.normalize(self.context-keys.mean(0))
        self.constant = F.normalize(engine.write(engine.zero[[34]]))

    def response(self, change: torch.Tensor) -> torch.Tensor:
        return F.normalize((change @ self.p)*self.gain)


def quantize(z: torch.Tensor) -> torch.Tensor:
    """Exactly one signed symbol forward, tanh straight-through derivative backward."""
    soft = z.tanh()
    hard = 2*(z >= 0).to(z)-1
    return hard + (soft-soft.detach())


class Writer(nn.Module):
    """Two physical channels, tied to one bit except for the wide control."""

    def __init__(self, seed: int):
        super().__init__()
        rng = torch.Generator().manual_seed(seed)
        self.feedback = nn.Parameter(.08*torch.randn(WIDTH, WIDTH, generator=rng))
        self.cross = nn.Parameter(.03*torch.randn(2, WIDTH, WIDTH, generator=rng))
        self.direct = nn.Parameter(.03*torch.randn(2, WIDTH, generator=rng))
        self.read = nn.Parameter(torch.tensor([[2., 0.], [2., 0.]]))

    def forward(self, bank: Dictionary, rows: torch.Tensor, mode: str) -> tuple:
        """Only first two events can write. No answer, position or final board input."""
        if mode not in (*ARMS, *INTERVENTIONS):
            raise ValueError(mode)
        engine = bank.engine
        cue, white = rows[:, 0], rows[:, 1]+100
        c = bank.context[cue]
        history = advance(c.new_zeros(len(c), 2*WIDTH), c)
        r = history[:, :WIDTH]
        if mode in ('blind', 'wide', 'constant'):
            r = bank.constant.expand_as(r)
        elif mode == 'swap':
            r = bank.context[99-cue]
        d = r @ self.feedback
        dx = F.normalize(d) @ engine.inject.T
        pulse = CAP*engine.event.x[white].norm(dim=1, keepdim=True)*dx
        if mode == 'cut':
            pulse = torch.zeros_like(pulse)
        if pulse.requires_grad:
            pulse.retain_grad()
        baseline = engine.zero[white]
        # Use F(x)-F(x) = 0 exactly under a zero pulse. Re-running only one
        # side at a new batch size could normalize a floating-point discrepancy.
        changed = pulse if mode in ('local', 'cut') else (
            engine.event.forward(engine.model.model, white, pulse)-baseline)
        response = bank.response(changed)
        event = bank.values[white]
        raw = event @ self.direct.T + torch.einsum('bi,kij,bj->bk', event, self.cross, response)
        z = quantize(raw if mode == 'wide' else raw.mean(1, keepdim=True).expand(-1, 2))
        history = advance(history, F.pad(z, (0, WIDTH-2)))
        for _ in range(rows.shape[1]-2):
            history = advance(history, torch.zeros_like(c))
        # Recover the two-write frame using only the elapsed time.
        for _ in range((2-rows.shape[1]) % 4):
            history = advance(history, torch.zeros_like(c))
        visible = history[:, :2]
        context = history[:, WIDTH:]
        slot = (context @ bank.context[[0, 99]].T).argmax(1)
        symbol = visible.gather(1, slot[:, None])[:, 0]
        weights = self.read[slot]
        score = weights[:, 0]*symbol+weights[:, 1]
        return score, visible, pulse
