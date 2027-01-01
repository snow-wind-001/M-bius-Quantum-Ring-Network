"""E21 online signed mailbox with finite native semantic interventions."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

ARMS = (
    'live',
    'direct',
    'hidden',
    'even',
    'head_cut',
    'query_cut',
    'flip',
    'order',
    'fixed',
    'fifo',
    'blank',
)


def rotate(x: np.ndarray, steps: int) -> np.ndarray:
    """Exact integer quarter-turn on the last coordinate pair of an arbitrary batch."""
    if x.shape[-1] != 2:
        raise ValueError('Expected paired components')
    if steps % 2:
        x = np.stack((-x[..., 1], x[..., 0]), axis=-1)
    return -x if steps % 4 >= 2 else x


class Context:
    """Responses are odd in the signed pulse. Scores are frozen independently of teacher labels."""

    def __init__(self, data: dict, mode: str, observed: Callable | None = None):
        if mode not in ARMS or (observed is not None and mode != 'live'):
            raise ValueError('Unrecognized or incompatible intervention')
        self.mode = mode
        self.mag = np.array(data['levels'])
        self.value = np.array(data['hidden']['mapping'])
        self.cos = np.array(data['hidden']['header_cos'])
        self.scores = {k: np.array(v['pulses']) for k, v in data['tables'].items()}
        self.endpoints = {k: np.array(v['native']) for k, v in data['tables'].items()}
        if not all(
            np.isfinite(v).all()
            for v in [self.value, self.cos, self.mag, *self.scores.values(), *self.endpoints.values()]
        ):
            raise ArithmeticError('Nonfinite semantic table')
        if self.value.shape != (2,) or self.mag.shape != (2,) or self.value[0] * self.value[1] != -1:
            raise ArithmeticError('Lost the two message or strength alternatives')
        self.observed = observed

    def respond(
        self, name: str, row: np.ndarray, level: np.ndarray, direction: np.ndarray
    ) -> np.ndarray:
        """One of two strengths times direction. All inputs follow numpy broadcasting."""
        if name not in ('title', 'query'):
            raise ValueError('Unknown stream')
        if self.mode == 'fixed':
            level = np.ones_like(level)
        if name == 'query' and self.mode == 'order':
            row = row % 2
        signed = direction * self.mag[level]
        if self.observed is not None:
            ids, gate = np.broadcast_arrays(row, signed)
            return self.observed(name, ids.ravel(), gate.ravel()).reshape(ids.shape)
        if name == 'title' and self.mode == 'hidden':
            return signed * self.cos[row]
        if (
            self.mode in ('direct', 'hidden')
            or (self.mode == 'head_cut' and name == 'title')
            or (self.mode == 'query_cut' and name == 'query')
        ):
            return signed * self.endpoints[name][row]
        return self.scores[name][level, row] * direction

    @staticmethod
    def read(pair: np.ndarray) -> np.ndarray:
        return pair[..., 0] / np.maximum(pair[..., 1], 1.0e-15)

    def encode(self, mail: np.ndarray, sender: np.ndarray, trace: list | None = None) -> np.ndarray:
        """Read [batch, time, 3] and return [batch, 2 hypotheses] for the queried sender."""
        if mail.ndim != 3 or mail.shape[2] != 3 or sender.shape != (len(mail),) or not mail.shape[1]:
            raise ValueError('Malformed stream')
        if np.any((mail[:, :, 0] < 0) | (mail[:, :, 0] > 1)) or np.any((sender < 0) | (sender > 1)):
            raise ValueError('Bad sender address')
        if np.any((mail[:, :, 1] < 0) | (mail[:, :, 1] >= len(self.cos))) or np.any(
            (mail[:, :, 2] < 0) | (mail[:, :, 2] >= 2)
        ):
            raise ValueError('Bad text index')
        state = np.zeros((len(mail), 2, 2, 2))
        users = np.arange(len(mail))
        rate = int(self.mode != 'fifo')
        for step, (source, title, msg) in enumerate(mail.transpose(1, 2, 0)):
            address = users, source
            prev = self.read(rotate(state[address], -step * rate))
            # The message body is available before its title is scored.
            b = self.value[msg, None]
            level = (abs(prev) > 0.5).astype(int)
            response = self.respond('title', title[:, None], level, b)
            polarity = np.sign(b * response)
            if self.mode == 'hidden':
                polarity = self.cos[title[:, None]]
            if self.mode == 'even':
                polarity = np.zeros_like(polarity)
            if self.mode == 'flip':
                polarity = -polarity
            weight = np.exp(6 * polarity * np.array([1.0, -1.0]))
            state = rotate(state, rate)
            state[address] += rotate(np.stack((weight * b, weight), -1), (step + 1) * rate)
            if trace is not None:
                trace.append((prev.copy(), level.copy(), response.copy()))
        return self.read(rotate(state[users, sender], -mail.shape[1] * rate))

    def options(self, content: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Two title hypotheses times two output signs, trailing four candidate decisions."""
        if np.any((q < 0) | (q >= len(self.endpoints['query']))):
            raise ValueError('Bad question index')
        level = (abs(content) > 0.5).astype(int)
        raw = self.respond('query', q[..., None], level, np.sign(content))
        if self.mode == 'blank':
            raw = np.zeros_like(raw)
        return np.concatenate((raw, -raw), axis=-1) > 0


class Learner:
    """Per-student four-way hypothesis test, with one unambiguous liability per time step."""

    def __init__(self):
        self.logs = np.zeros(4)
        self.pending = None
        self.seen = self.paid = 0

    def weights(self) -> np.ndarray:
        z = np.exp(self.logs - self.logs.max())
        return z / z.sum()

    def offer(self, options: np.ndarray) -> tuple[int, bool]:
        if self.pending is not None or options.shape != (4,) or options.dtype != bool:
            raise ValueError('Expected one ballot before settlement')
        probability = round(float(options @ self.weights()), 12)
        pick = int(probability > 0.5)
        buy = self.seen % 16 == 0 or 0.025 <= probability <= 0.975
        self.pending = options.copy(), pick, buy
        return pick, buy

    def settle(self, evidence: int | None) -> None:
        if self.pending is None:
            raise ValueError('No action to settle')
        options, _, buy = self.pending
        if (buy and evidence not in (-1, 0, 1)) or (not buy and evidence is not None):
            raise ValueError('Incorrect accounting')
        if evidence:
            self.logs += np.where(options == (evidence > 0), np.log(0.95), np.log(0.05))
            self.logs -= self.logs.max()
        self.seen += 1
        self.paid += int(buy)
        self.pending = None
