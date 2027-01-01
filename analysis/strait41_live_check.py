"""Smoke test on local frozen Qwen with scripted replies and a disposable private log."""
from __future__ import annotations

from itertools import cycle
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.strait41_live import ROOT, WEIGHTS, Room, local_encoder, model_id, parse

OUT = ROOT / 'analysis/results/strait41_live.json'


def check_live() -> dict:
    encoder = local_encoder('cuda')
    clauses = ((0, '清风', '请取这个位置上下左右四个邻点的平均值'),
               (0, '清风', '仅考虑候选点本身'),
               (1, '清风', '请把棋局倒回四手再比较'))
    replies = cycle('12112s')

    def reply(_):
        return next(replies)

    with TemporaryDirectory(prefix='strait41-live-') as directory:
        store = Path(directory) / 'temporary.json'
        room = Room(store, new=True)
        assert room.resume()
        resumed = []
        for j, (axis, label, clause) in enumerate(clauses):
            scores = parse(axis, clause, encoder)
            if j == 0:
                assert not room.start(axis, label, scores, lambda _: 'q', resumed.append)
                assert not room.student.cards
                room = Room(store)
                assert room.resume(reply, resumed.append)
                assert resumed[0] == resumed[1]
            else:
                assert room.start(axis, label, scores, reply, lambda _: None)
            before = model_id(room.student)
            room = Room(store)
            assert room.resume(readonly=True)
            assert before == model_id(room.student)
        assert len(room.student.shared) == 2
        assert len(room.student.aliases) == 3
        assert room.review(1, reply, lambda _: None)
        assert model_id(room.student) == before
        raw = store.read_text()
        assert all(clause not in raw for _, _, clause in clauses)
        assert store.stat().st_mode & 0o777 == 0o600
        again = Room(store)
        assert again.resume(readonly=True) and again.report() == room.report()
        assert model_id(again.student) == before and again.games == 7
        ledger = []
        for event in room.events:
            assert all(moves[-2:] == [100, 100] for moves in event['end']['games'])
            rows = event['rows']
            ledger.append(dict(review=event['review'], axis=event['axis'], explicit=event['explicit'],
                               actions=len(rows), paid=sum(r['bit'] >= 0 for r in rows),
                               skips=sum(r['bit'] == -1 for r in rows),
                               updates=sum(r['step'] is not None for r in rows),
                               nonzero=sum(bool(r['step'] and r['step'][0] > 0.) for r in rows)))
        return dict(source='scripted answers only, no human teaching', weights=WEIGHTS,
                    contract=room.data['contract'], ledger=ledger, policy=room.student.policy,
                    games=room.games, last_model=before, restored=True, same_pending=True,
                    review_unchanged=True)


if __name__ == '__main__':
    result = check_live()
    if OUT.exists():
        assert result == json.loads(OUT.read_bytes())
    else:
        with OUT.open('x') as handle:
            json.dump(result, handle, indent=2, allow_nan=False)
    print(result)
