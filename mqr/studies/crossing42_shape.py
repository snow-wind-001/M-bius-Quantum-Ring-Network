"""Public, board-local tactical planes for E42. No teacher or candidate input."""
from __future__ import annotations

import numpy as np

from mqr.studies.strait41_tape import NAMES as TAPE_NAMES

NAMES = TAPE_NAMES[:24] + (
    'four_liberties', 'enclosed_space', 'safe_extensions', 'ladder_risk',
    'ladder_escape', 'ladder_attack', 'black_after_play', 'white_after_play',
)

_BOARD = (1 << 100) - 1
_LEFT = sum(1 << i for i in range(0, 100, 10))
_RIGHT = _LEFT << 9
_DEPTH = 10


def _near(bits: int) -> int:
    return (((bits & ~_RIGHT) << 1) | ((bits & ~_LEFT) >> 1)
            | (bits << 10) | (bits >> 10)) & _BOARD


def _component(seed: int, mask: int) -> int:
    group = seed
    while True:
        new = group | (_near(group) & mask)
        if new == group:
            return group
        group = new


def _bits(mask: int):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def _groups(seeds: int, mask: int):
    while seeds:
        group = _component(seeds & -seeds, mask)
        yield group
        seeds &= ~group


def _play(own: int, other: int, bit: int) -> tuple[int, int, int] | None:
    """Play at one empty point. Check captures and suicide, ignoring history-based ko."""
    own |= bit
    empty = _BOARD ^ (own | other)
    for enemy in _groups(_near(bit) & other, other):
        if not (_near(enemy) & empty):
            other ^= enemy
            empty |= enemy
    liberty = _near(_component(bit, own)) & empty
    if liberty:
        return own, other, liberty
    return None


def _rescues(group: int, liberties: int, enemy: int, empty: int) -> int:
    """Extensions and countercaptures by a chain defending against atari."""
    points = liberties
    for adjacent in _groups(_near(group) & enemy, enemy):
        free = _near(adjacent) & empty
        if free.bit_count() == 1:
            points |= free
    return points


def _caught(own: int, enemy: int, target: int, attack: bool, depth: int) -> bool:
    """Forced capture in the bounded atari/escape tree, with unresolved leaves safe."""
    if not target & own:
        return True
    if not depth or (depth == 1 and not attack):
        return False
    group = _component(target, own)
    empty = _BOARD ^ (own | enemy)
    liberties = _near(group) & empty
    if liberties.bit_count() > (2 if attack else 1):
        return False
    if attack:
        for bit in _bits(liberties):
            step = _play(enemy, own, bit)
            if step and _caught(step[1], step[0], target, False, depth-1):
                return True
        return False
    for bit in _bits(_rescues(group, liberties, enemy, empty)):
        step = _play(own, enemy, bit)
        if step and not _caught(step[0], step[1], target, True, depth-1):
            return False
    return True


def _mark(row: np.ndarray, mask: int, value: float) -> None:
    for bit in _bits(mask):
        row[bit.bit_length()-1] = value


def _planes(view: np.ndarray) -> None:
    black = white = 0
    for k, color in enumerate(view[0].tolist()):
        if color == 1:
            black |= 1 << k
        elif color == -1:
            white |= 1 << k
        elif color != 0:
            raise ValueError('invalid stone in visible board')
    empty = _BOARD ^ (black | white)
    view[24:] = 0.
    for space in _groups(empty, empty):
        border = _near(space)
        sign = int(bool(border & black)) - int(bool(border & white))
        if sign:
            _mark(view[25], space, sign)

    for sign, own, enemy, row in ((1, black, white, 30), (-1, white, black, 31)):
        escapes = attacks = safe = 0
        for bit in _bits(empty):
            step = _play(own, enemy, bit)
            count = step[2].bit_count() if step else 0
            view[row, bit.bit_length()-1] = min(6, count) / 6. if count else -1.
            if count >= 3:
                safe |= bit

        for group in _groups(own, own):
            liberties = _near(group) & empty
            count = liberties.bit_count()
            _mark(view[26], group, sign * min(4, (liberties & safe).bit_count()) / 4.)
            if count == 4:
                _mark(view[24], group, sign)
            if count not in (1, 2):
                continue

            # Any member represents this group until it is captured as a whole.
            target = group & -group
            if count == 1:
                saved = 0
                for bit in _bits(_rescues(group, liberties, enemy, empty)):
                    step = _play(own, enemy, bit)
                    if step and not _caught(step[0], step[1], target, True, _DEPTH-1):
                        saved |= bit
                escapes |= saved
                risk = not saved
            else:
                forced = 0
                for bit in _bits(liberties):
                    step = _play(enemy, own, bit)
                    if step and _caught(step[1], step[0], target, False, _DEPTH-1):
                        forced |= bit
                attacks |= forced
                risk = bool(forced)
            if risk:
                _mark(view[27], group, sign)
        # If a point works for both colors, its signed indicator cancels.
        for bit in _bits(escapes):
            view[28, bit.bit_length()-1] += sign
        for bit in _bits(attacks):
            view[29, bit.bit_length()-1] -= sign


def enrich(x: np.ndarray) -> np.ndarray:
    """Replace redundant planes of one float32 [3,32,10,10] tape, one time at a time."""
    if x.shape != (3, 32, 10, 10) or x.dtype != np.float32:
        raise ValueError('expected float32 [3,32,10,10] tape')
    out = x.copy()
    for view in out.reshape(3, 32, 100):
        _planes(view)
    return out
