"""E26. Re-price every policy on the exact local trajectory, with no unbilled feedback."""
from __future__ import annotations

import json

import numpy as np

from experiments.sounder_engine_score import (
    ARMS, CHECKS, CHECK_LOCK, DATA, LIVE, NAMES, OUT as PRIMARY, ROOT, SEEDS, SHADOW,
    Student, aggregate, check, digest, encode, interval, load, panel, request, trace,
)
from mqr.studies.sounder_engine import LIMIT, agreements, transfer

PLAN = ROOT/'analysis/sounder_engine_replay_plan.md'
LOCK = '277732aa3590163de855378f83b777bed79f2b9518a7765133dafad26a609856'
OUT = DATA/'sounder_engine_replay.json'


def reason(learner: Student, user: int, text: tuple, key: np.ndarray) -> dict:
    """Account for exactly one novel decision in terms of evidence present before it."""
    current = learner.account(user)
    if text in current.archive.tags:
        return dict(kind='old')
    pairs = agreements(current.paid, current.sources)
    suggestion, eligible, votes = transfer(key, pairs, 'four')
    signal, allowed, count = transfer(key, pairs, 'guard')
    source = None
    if eligible:
        options = []
        for i, (candidate, scores) in enumerate(pairs):
            matches = candidate.keys@key
            j = int(np.argmax(matches))
            if matches[j]<LIMIT or len(scores)<4:
                continue
            sign = float(np.sign(scores.sum()))
            if np.all(sign*scores>0):
                options.append((len(scores), abs(scores.sum()), i, sign*candidate.signs[j]))
        best = max(options, key=lambda row: (row[0], row[1]))
        source = best[2]
        check(votes==best[0] and suggestion==best[3], 'source reconstruction')
    if not eligible:
        kind = 'no_valid_source'
    elif not allowed:
        kind = 'weak_vote' if abs(suggestion)<.7 else 'conflicting_votes'
    elif current.audit:
        kind = 'verification'
    else:
        kind = 'reuse'
    return dict(kind=kind, count=count, source=source, signal=signal, user=user)


def simulate(student: dict, keys: dict, log: str) -> tuple:
    """Reconstruct native guard or simulate policies using the fully paid local stream."""
    arms = ('guard',) if log=='guard' else ARMS
    agents = {n:Student(n) for n in (('guard',) if log=='guard' else NAMES)}
    games, details = {a:[] for a in arms}, []
    for i, game in enumerate(student['games'][log]):
        for a in arms:
            games[a].append(dict(events=[]))
        for j, event in enumerate(game['events']):
            idx = 4*i+j
            user, text, _ = request(student['roles'],student['stream'],idx)
            detail = reason(agents['guard'], user, text, encode(text,keys))
            old_action, paid = event['proposals'][0][:2]
            for a in arms:
                names = (a,)+SHADOW if a=='guard' and log=='local' else (a,)
                proposed, scored = [], []
                for name in names:
                    s = agents[name]
                    key = encode(text, None if name=='char' else keys)
                    force = proposed[0][1] if name in SHADOW else None
                    action = s.offer(user,text,key,event['vote'],force)
                    proposed.append(action)
                    if action[1]:
                        check(paid, 'a missing receipt was requested')
                        ok = bool(event['correct'][0]^old_action^action[0])
                        s.settle(ok)
                    else:
                        s.settle(None)
                    # Only score the unpaid action once its update is over.
                    scored.append(event['correct'][0]^old_action^action[0])
                if a=='guard':
                    check(proposed[0][1]==(detail['kind'] not in ('reuse','old')),
                          'unaccounted payment')
                    detail['ok'] = scored[0]
                    details.append(detail)
                if a==log:
                    check(list(proposed[0])==event['proposals'][0], 'changed owner')
                games[a][-1]['events'].append(dict(vote=event['vote'], proposals=[list(p) for p in proposed],
                                                   correct=scored))
    return dict(roles=student['roles'], stream=student['stream'], games=games,
                fees={k:s.fee for k,s in agents.items()}), details


def main() -> None:
    check(digest(CHECKS)==CHECK_LOCK and digest(PLAN)==LOCK, 'plan')
    if not PRIMARY.is_file():
        from experiments.sounder_engine_score import main as build_primary
        build_primary()
    data = json.loads(LIVE.read_text())
    main_record = json.loads(PRIMARY.read_text())
    check(main_record['parent']==digest(LIVE), 'different trajectories')
    keys = load()
    trial, diagnostics = [], {}
    for seed in SEEDS:
        s = data['streams'][str(seed)]
        scenario, logs = simulate(s, keys, 'local')
        _, raw = simulate(s, keys, 'guard')
        diagnostics[str(seed)] = dict(local=logs, guard=raw)
        trial.append(scenario)
    pop = {}
    for a in NAMES:
        raw = [trace(row, a, keys) for row in trial]
        pop[a] = {k:np.stack([z[k] for z in raw]) for k in raw[0]}
    metrics, sw = aggregate(trial,pop,panel(data)[0])
    paid, summary = {}, {}
    for name in NAMES:
        d = pop[name]['paid'].sum((1,2))
        gap = pop['guard']['paid'].sum((1,2))-d
        paid[name] = dict(total=int(d.sum()),guard_minus=interval(gap.mean(),sw@gap))
    for source in ('guard','local'):
        flat = [r for stream in diagnostics.values() for r in stream[source]]
        counts = {k:sum(x['kind']==k for x in flat) for k in sorted({r['kind'] for r in flat})}
        skips = [x for x in flat if x['kind']=='reuse']
        by_user = []
        for i in range(5):
            matches = [x for x in skips if x['user']==i]
            by_user.append(dict(skipped=len(matches), mistakes=sum(not x['ok'] for x in matches)))
        summary[source] = dict(reasons=counts, by_user=by_user,
                               incorrect=sum(not r['ok'] for r in skips))
    check(840-summary['guard']['reasons'].get('reuse',0)==
          main_record['ledger']['guard']['total'], 'physical bill')
    result = dict(source=digest(PRIMARY), plan=LOCK, explanation=diagnostics, decisions=summary,
                  groups={g:metrics[g] for g in ('all','shared','nonshared','weak','independent')},
                  ledger=paid)
    OUT.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False)+'\n')
    print(summary,paid)


if __name__=='__main__':
    main()
