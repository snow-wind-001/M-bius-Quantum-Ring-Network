"""E6 action-dependent two-decision Go teaching. No held-out score enters learning."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.relay_online import (CACHE, FORMS, OUT, QUESTIONS, ROOT, TEST_LAGS, first_hit,
                                      load_inputs, test_accuracy)
from mqr.studies.relay_arena import Arena, Episode, panel
from mqr.studies.relay_session import Session
from mqr.studies.relay_student import Learner, Query, design, phase_states


def schedule(seed: int) -> list[tuple[int, int | None]]:
    """Order interleaves axes. A follow-up rule depends on the physical white reply."""
    a, b = seed % 2, 1-seed % 2
    j = (seed//2) % 2
    return [(2*a, None), (2*a+1, None), (8+a+2*j, a), (2*b, None), (2*b+1, None),
            (10+b-2*j, b), (10+a-2*j, a), (8+b+2*j, b)]


def features_version() -> str:
    return hashlib.sha256(CACHE.read_bytes()+QUESTIONS.read_bytes()).hexdigest()


def interact(session: Session, ep: Episode, query: Query, goal: int, axis: int | None,
             questions: list[Query], event: np.ndarray, *, request: bool = True) -> tuple:
    """Resolve a full window before revealing primary or follow-up answers."""
    student = session.student
    k = student.search.selected
    x = design(ep.states[k])
    pre = student._column(student.route(query)[0])[1:1+2*student.width].copy()
    chosen = np.where(student.score(x, query) >= 0, 1, -1)
    boards = ep.commit(chosen)
    rec = dict(move=chosen.tolist(), gate=k, directions=len(student.directions))
    if axis is not None:
        branches, points = ep.continue_game(boards)
        rules = 2*axis + branches
        moves = np.stack([b.move_history for b in boards])
        # The chosen move and White's reply really enter this observation.
        # All older writes are represented by the clock-corrected pre-action state.
        state = ep.states[k].copy()
        for t in range(ep.moves.shape[1], moves.shape[1]):
            if not k or t < k:
                state[:, t % 2] += (-1 if (t//2) % 2 == 0 else 1)*event[t % 2, moves[:, t]]
        check = phase_states(event[np.arange(moves.shape[1]) % 2, moves], (k,))[k]
        np.testing.assert_allclose(state, check, atol=1e-12)
        second = np.empty(len(branches), dtype=int)
        for r in np.unique(rules):
            idx = rules == r
            second[idx] = np.where(student.score(design(state[idx]), questions[r]) >= 0, 1, -1)
        ok2 = ep.finish(boards, points, second, rules)
        rec.update(reply=moves[:, -1].tolist(), follow=rules.tolist(), chosen2=second.tolist(),
                   correct2=ok2.astype(int).tolist(), terminal=sum(b.game_over for b in boards))
    # No update occurs until every decision is fixed.
    y, correct = None, None
    if request:
        ok = ep.grade(boards, goal)
        correct = ok.astype(int).tolist()
        y = np.where(ok, chosen, -chosen)
        session.observe(ep.states, query, y)
    if axis is not None:
        for s, r, label in zip(state, rules, np.where(ok2, second, -second)):
            session.delay(s, questions[r], int(label))
    rec.update(correct=correct, paid=session.paid, queued=session.pending())
    return y, pre, rec


def study(seed: int, use_prior: bool, event: np.ndarray, forms: list, material: tuple,
          version: str) -> dict:
    progress, terminal, batches = material
    session = Session(Learner(event.shape[-1], shared=.25, slots=24), version, use_prior)
    phases = []
    start = perf_counter()
    for i, (goal, axis) in enumerate(schedule(seed)):
        student = session.student
        def evaluate(rule: int, form: int = 0) -> float:
            return test_accuracy(student, forms[form][rule], rule, progress)
        track = [evaluate(goal)]
        receipts = []
        before = [evaluate(2*axis+j, 5) for j in (0, 1)] if axis is not None else []
        for j, ep in enumerate(batches[i]):
            query = forms[FORMS[j % 4]][goal]
            y, linear, log = interact(session, ep, query, goal, axis, forms[5], event)
            receipts.append(log)
            track.append(evaluate(goal))
            for earlier in phases:
                earlier['revisit'].append(evaluate(earlier['goal']))
        session.archive(ep.states, query, y, linear)
        after = [evaluate(2*axis+j, 5) for j in (0, 1)] if axis is not None else []
        phases.append(dict(goal=goal, second_axis=axis, history=receipts, curve=track,
                           n80=first_hit(track), revisit=[track[-1]], skills=len(session.saved),
                           before_follow=before, after_follow=after))
        if i == 3:
            checkpoint = session.dump()
            restored = Session.load(checkpoint, version)
            for r in phases:
                old = forms[0][r['goal']]
                x = design(progress[1][student.search.selected])
                np.testing.assert_array_equal(student.score(x, old), restored.student.score(x, old))
            session = restored

    seconds = perf_counter()-start
    s = session.student
    if session.paid != 1024 or session.paid-session.pending() != s.n:
        raise RuntimeError('A feedback event was lost')
    for p in phases:
        q = p['goal']
        p['end'] = [test_accuracy(s, family[q], q, terminal) for family in forms]
        p['drop'] = p['revisit'][0]-min(p['revisit'])
    basic = [p for p in phases if p['second_axis'] is None]
    combo = [p for p in phases if p['second_axis'] is not None]
    moves = [h for p in combo for h in p['history']]
    ret = all(p['end'][0] >= .8 and min(p['revisit']) >= .8 and p['drop'] <= .05 for p in basic)
    passed = [p['n80'] is not None for p in combo]
    joint = ret and all(passed) and min(p['end'][0] for p in combo) >= .8
    def mean(a):
        return float(np.mean(a))
    metrics = dict(hit=mean(passed), wait=mean([p['n80'] if p['n80'] is not None else 64
                                                for p in combo]),
                   online=mean([h['correct'] for h in moves]),
                   follow=mean([h['correct2'] for h in moves]),
                   same_episode=mean([np.asarray(h['correct'])*h['correct2'] for h in moves]),
                   first_appearance=mean([combo[i]['before_follow'] for i in (0, 1)]),
                   after_visits=mean([combo[i]['after_follow'] for i in (2, 3)]),
                   old_coords=mean([p['end'][5] for p in basic]),
                   combo_coords=mean([p['end'][5] for p in combo]),
                   combo_words=mean([p['end'][3:5] for p in combo]),
                   combo=mean([p['end'][0] for p in combo]), old=mean([p['end'][0] for p in basic]),
                   worst_drop=max(p['drop'] for p in basic), joint=int(joint), keep=int(ret),
                   first_two=mean([p['curve'][-1] for p in combo[:2]]),
                   last_two=mean([p['curve'][-1] for p in combo[2:]]),
                   completed=sum(h['terminal'] for h in moves), pending=session.pending(),
                   steps=len(s.log), projected=sum(h['projected'] for h in s.log),
                   accepted=sum(h['step'] > 1e-10 for h in s.log), length=sum(h['step'] for h in s.log),
                   curriculum_time_s=seconds, checkpoint_bytes=len(checkpoint))
    metrics['paid_wait'] = 2*metrics['wait']
    return dict(seed=seed, prior=use_prior, paid=session.paid, metrics=metrics, actions=phases,
                cost=s.cost(), trace=s.log, gate=s.search.selected, archived=len(session.saved))


def main() -> None:
    event, forms = load_inputs()
    version = features_version()
    runs = []
    for seed in range(6601, 6617):
        arena = Arena(seed, event)
        progress = panel(arena, TEST_LAGS)
        terminal = panel(arena, TEST_LAGS)
        windows = [[arena.draw((2, 6, 10, 6)[i % 4]) for i in range(8 if a is None else 4)]
                   for _, a in schedule(seed)]
        for enabled in (True, False):
            runs.append(study(seed, enabled, event, forms['cue'],
                              (progress, terminal, windows), version))
    out = {}
    for i, arm in enumerate(('metric', 'plain')):
        out[arm] = {k: float(np.mean([r['metrics'][k] for r in runs[i::2]]))
                    for k in runs[0]['metrics']}
    rng = np.random.default_rng(66188)
    ids = np.hstack([rng.choice(np.arange(i, 16, 4), size=(10000, 4)) for i in range(4)])
    out['metric_minus_plain'] = {}
    for name in ('wait', 'paid_wait', 'online', 'combo', 'same_episode', 'old', 'joint', 'follow'):
        values = np.array([r['metrics'][name] for r in runs]).reshape(-1, 2)
        diff = values[:, 0]-values[:, 1]
        out['metric_minus_plain'][name] = [diff.mean(), *np.quantile(
            diff[ids].mean(1), [.025, .975]).tolist()]
    print(out)
    files = (Path(__file__), ROOT/'mqr/studies/relay_session.py', ROOT/'analysis/relay_live_plan.md')
    hashes = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (OUT/'relay_live.json').write_text(json.dumps(dict(summary=out, records=runs,
        features=version, sources=hashes), separators=(',', ':'), allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
