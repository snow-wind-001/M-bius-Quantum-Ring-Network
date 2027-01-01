"""Check local GPU language and CPU tactical inference with a disposable scripted journal."""
from __future__ import annotations

from itertools import cycle
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.crossing42_live import ROOT, Room, local_encoder, model_id, parse

OUT = ROOT/'analysis/results/crossing42_live.json'


def check_live(compact: bool=False) -> dict:
    """Use scripted choices without a human, an engine, an answer key or an exam."""
    encoder = local_encoder('cuda')
    clauses = ((0, '清风', '请取这个位置上下左右四个邻点的平均值'),
               (0, '清风', '仅考虑候选点本身'),
               (1, '清风', '请把棋局倒回四手再比较'))
    scores = [parse(axis, cue, encoder) for axis, _, cue in clauses]
    assert [int(np.argmax(s)) for s in scores] == [1, 0, 1]
    del encoder
    replies = cycle('12112s')

    def reply(_):
        return next(replies)

    def quiet(_):
        pass

    with TemporaryDirectory(prefix='crossing42-live-') as directory:
        store = Path(directory)/'temporary.json'
        room = Room(store, new=True, compact=compact)
        assert room.resume()
        for j, (axis, label, _) in enumerate(clauses):
            if j == 0:
                screens = []
                assert not room.start(axis, label, scores[j], lambda _: 'q', screens.append)
                assert not room.student.cards
                saved = store.read_bytes()
                room = Room(store)
                assert not room.resume(readonly=True)
                assert store.read_bytes() == saved
                room = Room(store)
                assert room.resume(reply, screens.append)
                assert screens[0] == screens[1]
            elif j == 1:
                old = room.student.shared['时间·清风'].copy()

                def verify(prompt):
                    if not room.student.cards:
                        np.testing.assert_array_equal(room.student.p, np.zeros(3))
                        np.testing.assert_array_equal(room.student.post[:3], .5*old)
                        np.testing.assert_array_equal(room.student.post[3:], .5*old)
                    return reply(prompt)

                assert room.start(axis, label, scores[j], verify, quiet)
            else:
                assert room.start(axis, label, scores[j], reply, quiet)
            before = model_id(room.student)
            room = Room(store)
            assert room.resume(readonly=True) and model_id(room.student) == before
        assert len(room.student.shared) == 2 and len(room.student.aliases) == 3
        assert room.review(1, reply, quiet)
        assert model_id(room.student) == before
        assert room.start(1, '未封存', scores[2], lambda _: 's', quiet)
        assert room.events[-1]['end']['index'] == 0 and len(room.student.aliases) == 3
        assert model_id(room.student) == before
        raw = store.read_text()
        assert all(clause not in raw for _, _, clause in clauses)
        assert store.stat().st_mode & 0o777 == 0o600
        again = Room(store)
        assert again.resume(readonly=True) and again.report() == room.report()
        assert model_id(again.student) == before and again.games == 9
        ledger = []
        for event in room.events:
            assert all(moves[-2:] == [100, 100] for moves in event['end']['games'])
            rows = event['rows']
            ledger.append(dict(review=event['review'], axis=event['axis'], explicit=event['explicit'],
                               index=event['end']['index'], actions=len(rows),
                               paid=sum(r['bit'] >= 0 for r in rows),
                               skips=sum(r['bit'] == -1 for r in rows),
                               updates=sum(r['step'] is not None for r in rows),
                               nonzero=sum(bool(r['step'] and r['step'][0] > 0.) for r in rows)))
        return dict(source='scripted answers only, no human teaching', weights=room.data['weights'],
                    compact=compact, memory=room.student.memory(),
                    contract=room.data['contract'], ledger=ledger, policy=room.student.policy,
                    games=room.games, sealed=len(room.lessons), last_model=before,
                    restored=True, same_pending=True, side_reset=True, retained_name=True,
                    review_unchanged=True, skipped_rolled_back=True)


if __name__ == '__main__':
    previous = json.loads(OUT.with_name('crossing42_live_first.json').read_bytes())
    result = check_live()
    compact = check_live(True)
    assert previous['ledger']==result['ledger']==compact['ledger']
    assert previous['last_model']==result['last_model']
    assert compact['memory']<result['memory']
    result['compact_check'] = compact
    if OUT.exists():
        assert result == json.loads(OUT.read_bytes())
    else:
        with OUT.open('x') as handle:
            json.dump(result, handle, indent=2, allow_nan=False)
    print(result)
