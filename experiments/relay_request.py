"""Pre-action requests in the two-decision loop, counting every delayed answer."""
from __future__ import annotations

import json

import numpy as np

from experiments.relay_live import features_version, interact, schedule
from experiments.relay_online import FORMS, OUT, TEST_LAGS, load_inputs, test_accuracy
from mqr.studies.bridge_board import labels
from mqr.studies.relay_arena import Arena, panel
from mqr.studies.relay_route import ContextSession, RouteLearner
from mqr.studies.relay_student import design

POLICIES = ('full', 'distinct', 'active')


def request_feedback(policy: str, repeated: bool, scores: np.ndarray) -> bool:
    """Ask on novel cues and optionally on uncertain repeats. No labels are available."""
    if policy not in POLICIES or scores.shape != (16,) or not np.isfinite(scores).all():
        raise ValueError('Invalid window or policy')
    return policy == 'full' or not repeated or (
        policy == 'active' and np.count_nonzero(np.abs(scores) >= .35) < 14)


def study(seed: int, policy: str, prior: bool, event: np.ndarray, forms: list,
          batches: list, terminal: tuple, progress: tuple, version: str, *,
          session_type: type[ContextSession] = ContextSession, audit_slots: bool = False) -> dict:
    model = RouteLearner(event.shape[-1], shared=.25, slots=24, align=True, continuity=True)
    session = session_type(model, version, prior)
    phases, tracks, audits = [], [], []
    for i, (rule, axis) in enumerate(schedule(seed)):
        seen, logs = set(), []
        for j, ep in enumerate(batches[i]):
            query = forms[FORMS[j % 4]][rule]
            key = query.cue.tobytes()
            scores = model.score(design(ep.states[model.search.selected]), query)
            ask = axis is None or request_feedback(policy, key in seen, scores)
            y, pre, receipt = interact(session, ep, query, rule, axis, forms[5], event, request=ask)
            if ask:
                seen.add(key)
            receipt.update(request=ask, scores=scores.tolist())
            logs.append(receipt)
            for line, (r, _) in zip(tracks, schedule(seed)):
                line.append(test_accuracy(model, forms[0][r], r, progress))
        if y is None:
            raise RuntimeError('This curriculum must finish on a novel question')
        existing = len(model.anchors)
        session.archive(ep.states, query, y, pre)
        if audit_slots:
            audits.append(dict(slots=[model.route(f[rule])[0] for f in forms[:3]],
                               protected=[s for _, s, _ in model.anchors[existing:]],
                               temporary=getattr(session, 'peak_bytes', 0)))
        tracks.append([test_accuracy(model, forms[0][rule], rule, progress)])
        phases.append(logs)
        if i == 3:
            session = session_type.load(session.dump(), version)
            model = session.student
    model.recent = -1
    end = np.array([[test_accuracy(model, forms[i][r], r, terminal) for i in (0, 3, 4, 5)]
                    for r, _ in schedule(seed)])
    new = np.array([a is not None for _, a in schedule(seed)])
    moved, second, paid = [], [], []
    for logs, windows, (r, a) in zip(phases, batches, schedule(seed)):
        if a is None:
            continue
        paid.append(sum(t['request'] for t in logs)*16)
        for t, ep in zip(logs, windows):
            ok = (t['move'] == labels(ep.moves[:, :4], r)).astype(int).tolist()
            if t['correct'] != (ok if t['request'] else None):
                raise AssertionError('Primary grades mismatch')
            t['offline'] = ok
            moved.extend(ok)
            second.extend(t['correct2'])
    if session.paid != 768+sum(paid) or session.paid != session.pending()+model.n:
        raise AssertionError('Lost or double-counted answer')
    old = [line for i, line in enumerate(tracks) if not new[i]]
    loss = max(t[0]-min(t) for t in old)
    keep = loss <= .05 and min(map(min, old)) >= .8 and end[~new, 0].min() >= .8
    metrics = dict(paid=session.paid, primary=sum(paid), pending=session.pending(),
                   early=np.mean(paid[:2]), late=np.mean(paid[2:]), first=np.mean(moved),
                   both=np.mean(np.array(moved)*second), combo=end[new, 0].mean(),
                   words=end[new, 1:3].mean(), coords=end[new, 3].mean(),
                   old=end[~new, 0].mean(), worst=loss, joint=int(keep and end[:, 0].min() >= .80),
                   strict=int(keep and end.min() >= .80), updates=len(model.log),
                   projected=sum(int(t['projected']) for t in model.log),
                   length=sum(t['step'] for t in model.log),
                   accepted=sum(t['step'] > 1e-10 for t in model.log))
    result = dict(seed=seed, policy=policy, prior=prior, metrics=metrics, phases=phases,
                  paid=paid, tracks=tracks, end=end.tolist(), cost=model.cost())
    if audit_slots:
        result['audit'] = audits
    return result


def summarize(rows: list) -> dict:
    """Pair by seed despite downstream action-induced changes to the observed stream."""
    rng = np.random.default_rng(7019)
    ids = np.hstack([rng.choice(np.arange(i, 16, 4), size=(10000, 4)) for i in range(4)])
    arms = {}
    for prior in (True, False):
        for policy in POLICIES:
            group = [r for r in rows if r['prior'] == prior and r['policy'] == policy]
            if [r['seed'] for r in group] != list(range(7001, 7017)):
                raise ValueError('Incomplete comparison')
            arms[policy if prior else policy+'_plain'] = {
                k: np.array([r['metrics'][k] for r in group]) for k in group[0]['metrics']}
    out = {k: {m: float(v.mean()) for m, v in t.items()} for k, t in arms.items()}
    for a, b in [('active', 'full'), ('distinct', 'full'), ('active', 'distinct'),
                 *[(p, p+'_plain') for p in POLICIES]]:
        out[a+'-'+b] = {}
        for k in arms[a]:
            d = arms[a][k]-arms[b][k]
            out[a+'-'+b][k] = [float(d.mean()), *np.quantile(d[ids].mean(1), [.025, .975]).tolist()]
    return out


def main() -> None:
    event, p = load_inputs()
    version, rows = features_version(), []
    for seed in range(7001, 7017):
        arena = Arena(seed, event)
        progress, terminal = [panel(arena, TEST_LAGS) for _ in range(2)]
        batches = [[arena.draw((2, 6, 10, 6)[j % 4]) for j in range(8 if a is None else 4)]
                   for _, a in schedule(seed)]
        for prior in (True, False):
            for policy in POLICIES:
                rows.append(study(seed, policy, prior, event, p['cue'], batches, terminal,
                                  progress, version))
    summary = summarize(rows)
    (OUT/'relay_request.json').write_text(json.dumps(dict(features=version, summary=summary,
        records=rows), allow_nan=False, separators=(',', ':'))+'\n')
    for k, s in summary.items():
        if '-' not in k:
            print(k, {n: round(v, 4) for n, v in s.items()})


if __name__ == '__main__':
    main()
