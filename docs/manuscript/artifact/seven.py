"""Exhaust the seven-write construction using exact classes and numeric rotations."""
from collections import Counter, defaultdict
from cmath import exp
from itertools import product
from math import pi, sqrt


def encode(signs: tuple[int, ...], offset: float) -> tuple[complex, ...]:
    """Apply the three planar updates with unit retention and a common offset."""
    states = []
    for j in range(3):
        q = exp(1j * ((2 * j + 1) * pi / 6 + offset))
        value = 0j
        for sign in signs:
            value = q * value + sign / sqrt(3)
        states.append(value)
    return tuple(states)


def check() -> None:
    """Use integer sufficient statistics to avoid treating roundoff as information."""
    counts = defaultdict(Counter)
    two_correct = 0
    columns = [encode((1,) + (0,) * k, 0) for k in range(5, -1, -1)]
    for signs in product((-1, 1), repeat=7):
        key = signs[1:6] + (signs[-1] - signs[0],)
        counts[key][signs[0]] += 1
        h = encode(signs, 0)
        decoded = [sum((x.conjugate() * y).real for x, y in zip(col, h))
                   for col in columns]
        assert max(abs(a - b) for a, b in zip(decoded, key)) < 1e-12
        middle = tuple(round(v) for v in decoded[:5])
        known = encode((0, *middle, 0), pi / 6)
        second = encode(signs, pi / 6)
        total = sum((x - y).real for x, y in zip(second, known)) / sqrt(3)
        assert abs(total - (signs[0] + signs[-1])) < 1e-12
        two_correct += abs((total - decoded[-1]) / 2 - signs[0]) < 1e-12
    best = sum(max(c.values()) for c in counts.values())
    assert (len(counts), best, two_correct) == (96, 96, 128)
    print(f"{len(counts)} classes, single state {best}/128, two states {two_correct}/128")


if __name__ == "__main__":
    check()
