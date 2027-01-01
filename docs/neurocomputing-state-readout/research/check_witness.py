"""Verify both the full-history and the suffix-only legality witnesses."""
import json
from math import factorial
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not (HERE / 'mqr/go.py').is_file():
    sys.path.insert(0, str(HERE.parents[2]))
from mqr.go import GoBoard


def distance(a: int, b: int) -> int:
    return (a//10-b//10)**2+(a%10-b%10)**2


def verify() -> None:
    assert __debug__
    w = json.loads((HERE/'witness.json').read_text())
    history = w['history']
    prefix = history[:72]
    marker = history[72]
    assert len(history) == 96 and len(set(prefix)) == 72
    assert marker == w['marker'] == 59 and marker not in prefix
    free = set(range(100)) - set(prefix)
    assert all(any(distance(p, q)==1 for q in free) for p in prefix)
    board = GoBoard(10)
    for p in prefix:
        assert not board.play(p).captures
    relaxed = board.copy()
    relaxed.position_history = {relaxed.position_key()}
    for b in (relaxed, board):
        for p in history[72:]:
            b.play(p)
            assert b.board[marker] == 1
        menu = b.legal_moves(include_pass=False)
        assert menu == w['menu'] and len(menu)==15
        for q in menu:
            trial = b.copy()
            trial.play(q)
            assert trial.board[marker]==1
    assert relaxed.position_key()==board.position_key()
    for start in (0,1):
        orders = {tuple(sorted(menu, key=lambda q:(distance(p,q),q))) for p in prefix[start::2]}
        assert len(orders)==w['distinct'][start]==36
    assert int(w['worlds']) == factorial(36)**2
    assert (factorial(36)**2-1).bit_length()==w['ceiling']==277
    print("Full history and suffix-only checks passed. 15 choices, 36+36 rankings, 277 bits.")


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled.")
    verify()
