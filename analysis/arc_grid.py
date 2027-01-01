"""Exhaustive verification of the noiseless and one-error paths of grid correction."""
from __future__ import annotations

from collections import Counter
from itertools import permutations
import json

from mqr.studies.arc_noise import Grid
from mqr.studies.arc_protocol import ALL, REPLY
from mqr.studies.tidal_words import OUT


def verify_grid() -> dict:
    cases = Counter()
    for hint in (None, *range(6)):
        for label in ALL:
            for wrong in range(-1,8):
                s = Grid(hint)
                while (q := s.next_question()) != -1:
                    vote = s.commit(q,(1,0))
                    s.grade((vote == 1-REPLY[label][q]) != (s.steps == wrong))
                assert s.best == label and s.steps > wrong and s.steps <= 9
                assert len(set(s.asked[:8])) == min(8, s.steps)
                if wrong == -1:
                    assert s.steps == 8
                cases[f'{"clean" if wrong == -1 else "fault"}_{s.steps}'] += 1
    return dict(cases)


def wide() -> int:
    """Independent three-bit check. The two duplicates are the only possible bad rows."""
    cases = 0
    for p in permutations(range(8)):
        for bad in range(8):
            for offset in (1,2,4):
                received = list(p)
                received[bad] ^= offset
                seen = set(received)
                missing = next(iter(set(range(8))-seen))
                left, right = [i for i, value in enumerate(received) if received.count(value) == 2]
                bit = missing ^ received[left]
                assert bit in (1,2,4)
                row = left if (p[left] & bit) == (missing & bit) else right
                received[row] = missing
                assert tuple(received) == p
                cases += 1
    return cases


if __name__ == '__main__':
    path = OUT/'arc_grid.json'
    result = dict(two=verify_grid(),three=wide())
    print(result)
    if path.exists():
        assert json.loads(path.read_bytes()) == result
    else:
        path.write_text(json.dumps(result,sort_keys=True)+'\n')
