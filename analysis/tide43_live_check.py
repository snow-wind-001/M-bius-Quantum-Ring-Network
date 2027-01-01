"""E43 one-encoder smoke test with a disposable journal and scripted preference switches."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.tide43_live import ROOT, Room, local_encoder, model_id, parse

OUT = ROOT/'analysis/results/tide43_live.json'


def synthetic(room: Room, hidden: int, sign: int):
    """Read only the visible menu after commitment. No human, second network or exam."""
    menu = room.predictor.menu
    observed = []

    def observe(history, axis, explicit, pts):
        values = menu(history, axis, explicit, pts)
        observed[:] = [pts, values]
        return values

    room.predictor.menu = observe

    def scripted(_):
        # This rule uses the student's own frozen board estimates. It tests the interface only.
        row = json.loads(room.path.read_bytes())['data']['events'][-1]['rows'][-1]
        assert row['bit'] is None and row['step'] is None
        pts, x = observed
        a, b = row['decision']['pair']
        diff = sign*(x[pts.index(b), hidden]-x[pts.index(a), hidden])
        return '2' if diff > 0 or (diff == 0 and b < a) else '1'

    return scripted


def check_live() -> dict:
    """Exercise change, return, review and an empty lesson using one real local Qwen."""
    clauses = ('请取这个位置上下左右四个邻点的平均值', '仅考虑候选点本身')
    encoder = local_encoder('cuda')
    scores = [parse(0, cue, encoder) for cue in clauses]
    assert [int(np.argmax(v)) for v in scores] == [1, 0]
    del encoder
    schedule = [(0, 1), (2, -1), (0, 1)]

    def quiet(_):
        pass

    with TemporaryDirectory(prefix='tide43-live-') as directory:
        store = Path(directory)/'scripted.json'
        room = Room(store, new=True)
        assert room.resume()
        screens = []
        assert not room.start(0, '清风', scores[0], lambda _: 'q', screens.append)
        assert not room.student.cards
        saved = store.read_bytes()
        pending = Room(store)
        assert not pending.resume(readonly=True) and store.read_bytes() == saved
        room = Room(store)
        assert room.resume(synthetic(room, *schedule[0]), screens.append)
        assert screens[0] == screens[1]
        for j in (1, 2):
            room = Room(store)
            assert room.resume(readonly=True)
            old = room.student.credit.copy()
            sources = room.student.options('时间·清风')
            script = synthetic(room, *schedule[j])

            def reply(prompt):
                if not room.student.cards:
                    np.testing.assert_array_equal(room.student.p, np.zeros(3))
                    np.testing.assert_allclose(room.student.credit, .85*old+.05, atol=1.e-12)
                    np.testing.assert_allclose(room.student.post[:3], room.student.credit@sources/2.,
                                               atol=1.e-12)
                return script(prompt)

            assert room.start(0, '清风', scores[j % 2], reply, quiet)
        assert len(room.lessons) == 3 and len(room.student.latest) == 1
        before = model_id(room.student)
        answers = iter('12s12212')
        assert room.review(1, lambda _: next(answers), quiet)
        assert model_id(room.student) == before
        assert room.start(0, '未封存', scores[0], lambda _: 's', quiet)
        assert room.events[-1]['end']['index'] == 0 and model_id(room.student) == before
        raw = store.read_text()
        assert all(cue not in raw for cue in clauses)
        assert store.stat().st_mode & 0o777 == 0o600
        again = Room(store)
        assert again.resume(readonly=True) and again.report() == room.report()
        assert model_id(again.student) == before and again.games == 9
        ledger = []
        for ev in room.events:
            assert all(moves[-2:] == [100, 100] for moves in ev['end']['games'])
            rows = ev['rows']
            ledger.append(dict(review=ev['review'], index=ev['end']['index'], explicit=ev['explicit'],
                               actions=len(rows), paid=sum(r['bit'] >= 0 for r in rows),
                               skips=sum(r['bit'] == -1 for r in rows),
                               updates=sum(r['step'] is not None for r in rows),
                               nonzero=sum(bool(r['step'] and r['step'][0] > 0.) for r in rows),
                               start=rows[0]['decision']['credit'], end=ev['mixture']['credit']['weights'],
                               inferred=ev['mixture']['switch']))
        return dict(source='scripted on the same frozen estimates, no human or engine',
                    scripted_rules=schedule, weights=room.data['weights'], memory=room.student.memory(),
                    contract=room.data['contract'], ledger=ledger, policy=room.student.mode,
                    games=room.games, sealed=len(room.lessons), last_model=before, restored=True,
                    same_pending=True, side_reset=True, retained_credit=True, review_unchanged=True,
                    skipped_rolled_back=True, no_raw_clauses=True)


if __name__ == '__main__':
    result = check_live()
    if OUT.exists():
        assert json.loads(json.dumps(result)) == json.loads(OUT.read_bytes())
    else:
        with OUT.open('x') as handle:
            json.dump(result, handle, indent=2, allow_nan=False)
    print(result)
