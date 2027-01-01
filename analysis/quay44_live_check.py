"""E44 local-only scripted integration check. No human evidence or teacher calls."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.quay44_live import POLICY, ROOT, Room, local_encoder, model_id, parse
from mqr.studies.tide43_mixture import Recall

OUT = ROOT/'analysis/results/quay44_live.json'


def scripted(room: Room, hidden: int, sign: int):
    """Answer from the learner's own frozen estimate, after an action is durably committed."""
    forecast = room.predictor.menu
    observed = []

    def observe(history, axis, explicit, pts):
        values = forecast(history, axis, explicit, pts)
        observed[:] = [pts, values]
        return values

    room.predictor.menu = observe

    def answer(_):
        event = json.loads(room.path.read_bytes())['data']['events'][-1]
        row = event['rows'][-1]
        assert row['bit'] is None and row['step'] is None
        assert row['decision']['before'] == model_id(room.student)
        pts, values = observed
        a, b = row['decision']['pair']
        gap = sign*(values[pts.index(b), hidden]-values[pts.index(a), hidden])
        return '2' if gap > 0 or (gap == 0 and b < a) else '1'

    return answer, forecast


def ledger_entry(event: dict) -> dict:
    """Separate what was asked from what was actually answered."""
    assert all(game[-2:] == [100, 100] for game in event['end']['games'])
    rows = event['rows']
    answered = [r for r in rows if r['bit'] >= 0]
    second = [r['decision'] for r in answered if r['decision']['alternative'] is not None]
    paid = [r for r in rows if r['step'] is not None]
    assert len(paid) <= 4
    if event['review'] or event['end']['index'] == 0:
        assert not paid and not second
    else:
        assert 2 <= len(paid) and len(paid) == len(answered)
        assert len(second) == 1 and second[0] == paid[1]['decision']
    return dict(review=event['review'], index=event['end']['index'], explicit=event['explicit'],
                actions=len(rows), replies=len(answered), skips=sum(r['bit'] == -1 for r in rows),
                updates=len(paid), nonzero=sum(r['step'][0] > 0 for r in paid),
                second_changed=second[0]['alternative'] != second[0]['pair'] if second else None,
                start=rows[0]['decision']['credit'], end=event['mixture']['credit'],
                drift=event['mixture']['drift'], inferred=event['mixture']['switch'])


def check_live() -> dict:
    """Use one local Qwen instance, then teach seven courses across a block boundary."""
    clauses = [(0, '请取这个位置上下左右四个邻点的平均值'), (0, '仅考虑候选点本身'),
               (1, '退回四手以前'), (1, '用八手前的局面')]
    encoder = local_encoder('cuda')
    scores = [parse(axis, cue, encoder) for axis, cue in clauses]
    assert [int(np.argmax(v)) for v in scores] == [1, 0, 1, 2]
    del encoder
    # Public cue index, private meaning, private side. No private rule reaches start().
    schedule = [(0, 0, 1), (1, 2, -1), (0, 0, 1), (2, 2, -1),
                (3, 1, 1), (1, 0, -1), (2, 2, 1)]

    def quiet(_):
        pass

    with TemporaryDirectory(prefix='quay44-live-') as directory:
        store = Path(directory)/'scripted.json'
        room = Room(store, new=True)
        assert room.resume()
        screens = []
        first, _ = scripted(room, *schedule[0][1:])

        def pause(prompt):
            return 'q' if room.student.cards else first(prompt)

        assert not room.start(0, '清风', scores[0], pause, screens.append)
        assert len(room.student.cards) == 1
        saved = store.read_bytes()
        pending = Room(store)
        assert not pending.resume(readonly=True) and store.read_bytes() == saved
        assert model_id(pending.student) == model_id(room.student)
        room = Room(store)
        reply, forecast = scripted(room, *schedule[0][1:])
        interrupted = screens[-1]
        screens.clear()
        assert room.resume(reply, screens.append)
        assert screens[0] == interrupted
        room.predictor.menu = forecast
        archive = [room.student.recall(0)]
        for j, (idx, meaning, side) in enumerate(schedule[1:], start=1):
            axis = clauses[idx][0]
            alias = ('时间·清风', '区域·清风')[axis]
            prior = .85*room.student.credit+.05
            sources = Recall.options(room.student, alias)
            answer, forecast = scripted(room, meaning, side)

            def respond(prompt):
                np.testing.assert_allclose(room.student.credit, prior, atol=1.e-12, rtol=0.)
                if not room.student.cards:
                    np.testing.assert_array_equal(room.student.p, np.zeros(3))
                    np.testing.assert_allclose(room.student.post[:3], prior@sources/2., atol=1.e-12)
                return answer(prompt)

            assert room.start(axis, '清风', scores[idx], respond, quiet)
            room.predictor.menu = forecast
            for k, original in enumerate(archive):
                np.testing.assert_allclose(room.student.recall(k), original, atol=1.e-12, rtol=0.)
            archive.append(room.student.recall(j))
        assert len(room.lessons) == 7 and len(room.student.blocks) == 2
        assert room.student.latest == {'时间·清风': 5, '区域·清风': 6}
        before = model_id(room.student)
        answers = iter('12s12212')
        assert room.review(1, lambda _: next(answers), quiet)
        assert model_id(room.student) == before
        assert room.start(0, '未封存', scores[0], lambda _: 's', quiet)
        assert room.events[-1]['end']['index'] == 0 and model_id(room.student) == before
        raw = store.read_text()
        assert all(cue not in raw for _, cue in clauses)
        assert store.stat().st_mode & 0o777 == 0o600
        again = Room(store)
        assert again.resume(readonly=True) and again.report() == room.report()
        assert model_id(again.student) == before and again.games == 17
        assert store.read_text() == raw
        ledger = [ledger_entry(ev) for ev in room.events]
        return dict(source='scripted on the same frozen estimates, no human or engine',
                    scripted_rules=schedule, weights=room.data['weights'], memory=room.student.memory(),
                    contract=room.data['contract'], ledger=ledger, policy=POLICY, blocks=len(again.student.blocks),
                    games=room.games, sealed=len(room.lessons), last_model=before, restored=True,
                    same_pending_second=True, side_reset=True, retained_credit=True, review_unchanged=True,
                    skipped_rolled_back=True, no_raw_clauses=True, sealed_readout_unchanged=True)


if __name__ == '__main__':
    result = check_live()
    if OUT.exists():
        assert json.loads(json.dumps(result)) == json.loads(OUT.read_bytes())
    else:
        with OUT.open('x') as handle:
            json.dump(result, handle, indent=2, allow_nan=False)
    print(result)
