"""A paired follow-up on novel wording during actual, action-dependent interactions."""
from __future__ import annotations

import json

import numpy as np

from experiments.relay_live import features_version, interact, schedule
from experiments.relay_online import FORMS, OUT, TEST_LAGS, load_inputs, test_accuracy
from mqr.studies.relay_arena import Arena, panel
from mqr.studies.relay_route import ContextSession, RouteLearner

NAMES = ('original', 'align', 'recent', 'both', 'both_plain')


def study(seed: int, name: str, event: np.ndarray, forms: list,
          batches: list, terminal: tuple, version: str) -> dict:
    model = RouteLearner(event.shape[-1], shared=.25, slots=24,
                         align=name in ('align', 'both', 'both_plain'),
                         continuity=name in ('recent', 'both', 'both_plain'))
    session = ContextSession(model, version, name != 'both_plain')
    phases = []
    for i, (rule, axis) in enumerate(schedule(seed)):
        logs = []
        for j, ep in enumerate(batches[i]):
            query = forms[FORMS[j % 4]][rule]
            y, pre, receipt = interact(session, ep, query, rule, axis, forms[5], event)
            logs.append(receipt)
        session.archive(ep.states, query, y, pre)
        phases.append(dict(goal=rule, second_axis=axis, history=logs))
        if i == 3:
            session = ContextSession.load(session.dump(), version)
            model = session.student
    if session.paid != 1024:
        raise ValueError('Feedback mismatch')
    def exam() -> np.ndarray:
        return np.array([[test_accuracy(model, forms[i][q], q, terminal) for i in (0, 3, 4, 5)]
                         for q, _ in schedule(seed)])
    carry = exam()
    model.recent = -1
    end = exam()
    new = np.array([a is not None for q, a in schedule(seed)])
    joint = [p for p in phases if p['second_axis'] is not None]
    first = np.asarray([[h['correct'] for h in p['history']] for p in joint])
    second = np.asarray([[h['correct2'] for h in p['history']] for p in joint])
    stats = dict(online=first.mean(), follow=second.mean(), both=(first*second).mean(),
                 basic=end[~new, 0].mean(), combo=end[new, 0].mean(),
                 words=end[new, 1:3].mean(), coordinates=end[new, 3].mean(),
                 held_old=end[~new, 1:3].mean(), carry_words=carry[new, 1:3].mean(),
                 carry_coords=carry[new, 3].mean(), old_coords=end[~new, 3].mean(),
                 all8=int(end[:, 0].min() >= .80), strict=int(end.min() >= .80))
    return dict(seed=seed, method=name, metrics=stats, phases=phases,
                gate=model.search.selected, pending=session.pending(),
                end=end.tolist(), carry=carry.tolist(), window=first.mean(2).tolist())


def summarize(rows: list) -> dict:
    rng = np.random.default_rng(67198)
    idx = np.hstack([rng.choice(np.arange(i, 16, 4), size=(10000, 4)) for i in range(4)])
    metrics = {}
    for j, name in enumerate(NAMES):
        subset = rows[j::len(NAMES)]
        if [r['seed'] for r in subset] != list(range(6701, 6717)):
            raise ValueError('Not a complete pair')
        metrics[name] = {k: float(np.mean([r['metrics'][k] for r in subset]))
                         for k in subset[0]['metrics']}
    for a, b in [('align', 'original'), ('recent', 'original'), ('both', 'original'),
                 ('both', 'recent'), ('both', 'both_plain')]:
        diff = {}
        for k in metrics[a]:
            ab = np.asarray([r['metrics'][k] for r in rows]).reshape(-1, len(NAMES))
            d = ab[:, NAMES.index(a)]-ab[:, NAMES.index(b)]
            diff[k] = [float(d.mean()), *np.quantile(d[idx].mean(1), [.025, .975]).tolist()]
        metrics[a+'-'+b] = diff
    return metrics


def main() -> None:
    event, prompts = load_inputs()
    version = features_version()
    rows = []
    for seed in range(6701, 6717):
        arena = Arena(seed, event)
        terminal = panel(arena, TEST_LAGS)
        batches = [[arena.draw((2, 6, 10, 6)[i % 4]) for i in range(8 if a is None else 4)]
                   for _, a in schedule(seed)]
        rows.extend(study(seed, name, event, prompts['cue'], batches, terminal, version)
                    for name in NAMES)
    summary = summarize(rows)
    for name in NAMES:
        print(name, {k: round(v, 4) for k, v in summary[name].items()})
    (OUT/'relay_route.json').write_text(json.dumps(dict(summary=summary, records=rows,
        features=version), allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
