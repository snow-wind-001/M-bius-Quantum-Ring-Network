"""E14. Learn a block signature from old positive writes and switch among candidate histories."""
from __future__ import annotations

import numpy as np


def signatures(block: np.ndarray) -> np.ndarray:
    """Four Boolean invariants per [...,4] block: same half for each axis and color."""
    b = np.asarray(block)
    if (b.ndim < 1 or b.shape[-1] != 4 or b.dtype.kind not in 'iu'
            or (b < 0).any() or (b > 99).any()):
        raise ValueError('Expected full 10x10 placement blocks')
    q = np.stack((b >= 50, b % 10 >= 5), axis=-1)
    return (q[..., :2, :] == q[..., 2:, :]).reshape(*b.shape[:-1], 4)


class BlockFilter:
    """Record only axis/color tests constant across previous unlabelled write windows."""

    def __init__(self, reference: np.ndarray):
        x = signatures(reference).reshape(-1, 4)
        if len(x) < 2:
            raise ValueError('Need previous evidence')
        self.value = x[0].copy()
        self.keep = (x == self.value).all(0)

    def select(self, histories: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For each [N,T] stream return first and last five matches, plus counts.

        Four-move cadence, no backtracking. The two [N,20] buffers use uint8.
        """
        x = np.asarray(histories)
        if x.ndim != 2 or not len(x) or x.shape[1] % 4 or x.shape[1] > 100:
            raise ValueError('Expected aligned 10x10 histories')
        first = np.zeros((len(x), 5, 4), dtype=np.uint8)
        last = np.zeros_like(first)
        count = np.zeros(len(x), dtype=np.uint8)
        for j in range(0, x.shape[1], 4):
            b = x[:, j:j+4]
            match = ((signatures(b) == self.value) | ~self.keep).all(1)
            write = match & (count < 5)
            first[write, count[write]] = b[write]
            last[match, :-1] = last[match, 1:]
            last[match, -1] = b[match]
            count += match
        if (count < 5).any():
            raise ValueError('Too few matching events')
        return first.reshape(-1, 20), last.reshape(-1, 20), count


class Switch:
    """One bit of experience. No current label can alter a committed action."""

    def __init__(self, mode: str):
        if mode not in ('active', 'random', 'sparse', 'first'):
            raise ValueError('Unknown policy')
        self.mode, self.tick, self.choice, self.pending = mode, 0, 0, None

    def offer(self, options: np.ndarray, lottery: int) -> tuple[np.ndarray, np.ndarray]:
        """Commit [32] signs and zero or one purchases from [2,32] candidate decisions."""
        if (self.pending is not None or options.shape != (2, 32)
                or not np.isin(options, (-1,1)).all() or not 0 <= lottery < 32):
            raise ValueError('Expected a settled window and two valid action vectors')
        differ = options[0] != options[1]
        mask = np.zeros(32, dtype=bool)
        if self.mode == 'random':
            mask[lottery] = True
        elif self.mode == 'active' or (self.mode == 'sparse' and self.tick % 4 == 0):
            mask[np.flatnonzero(differ)[:1]] = True
        self.pending = differ[mask].tolist()
        return options[self.choice].copy(), mask

    def settle(self, verdicts: list[bool]) -> None:
        """Use just the paid correctness of a committed action for the next window."""
        if (self.pending is None or len(verdicts) != len(self.pending)
                or not all(type(x) is bool for x in verdicts)):
            raise ValueError('One Boolean per requested row')
        if self.pending == [True] and not verdicts[0]:
            self.choice = 1-self.choice
        self.tick += 1
        self.pending = None
