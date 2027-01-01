"""Independent E8 pair-holdout audit. Recompute observed drift for every arm."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import Counter
from statistics import fmean

import numpy as np

if __package__:
    from .factor_audit import OPS, OUT, PAIRS, ROOT, check, course, first_pass, grade, rubric, teacher
else:
    from factor_audit import OPS, OUT, PAIRS, ROOT, check, course, first_pass, grade, rubric, teacher

ARMS = ('atoms', 'pair', 'local', 'ridge', 'lexical', 'flat', 'informed')


def schedule(seed: int) -> tuple:
    """Reproduce the shared base order and the independent withheld-pair course."""
    atoms = np.random.default_rng([seed, 801]).permutation(4).tolist()
    pair = PAIRS[(seed-8201) % 6]
    visible = [p for p in PAIRS if p != pair]
    rng = np.random.default_rng([seed, 826])
    order = {op: rng.permutation(5) for op in OPS}
    lessons = [(*visible[order[k][j]], int(k)) for j in range(5) for k in rng.permutation(OPS)]
    hidden = [(*pair, k) for k in OPS]
    check(all(z[:2] != pair for z in lessons) and len(set(lessons+hidden)) == 24,
          'Pair exposure')
    return atoms, lessons, hidden


def receipts(z: dict, windows: list, seed: int, l: int, counts: Counter) -> list:
    """Reconstruct paid labels and both decisions. Drift is measured separately."""
    check(len(z['trace']) == 4, 'Four teaching windows')
    fees = [0]
    for j, (t, window) in enumerate(zip(z['trace'], windows)):
        a, b, y = t['a'], t['b'], t['labels']
        axis = (seed+l+j) % 2
        branch = [int(x == -1) for x in a]
        check(t['done'] == len(a) == len(b) == len(y) == 16 and set(a+b) <= {-1, 1}
              and axis == t['axis'] and branch == t['branch'], 'Commitment')
        truth = [teacher(x, z['task'])[1] for x in window]
        other = [2*x[2*axis+p]-1 for x, p in zip(window, branch)]
        ok = [x == v for x, v in zip(truth, a)]
        ok2 = [x == v for x, v in zip(other, b)]
        check((sum(ok), sum(ok2), sum(x and v for x, v in zip(ok, ok2))) ==
              (t['first'], t['second'], t['both']), 'Branch action grade')
        mask = [x != 0 for x in y]
        n = sum(mask)
        check(all(x in (0, v) for x, v in zip(y, truth)) and t['n'] == n
              and t['hits'] == sum(x == v for x, v in zip(y, a)), 'Primary payment')
        check(0 <= t['next'] < 70 and 1 <= t['ties'] <= 70 and 0 <= t['errors'] <= fees[-1]+n,
              'Candidate range')
        if j == 0:
            check(n == 4, 'Initial request')
        else:
            prev = z['trace'][j-1]
            check(prev['next'] == t['prior'], 'Candidate handoff')
            if j == 1:
                check(prev['ties'] > 1 or n == 0, 'Second request')
            if j == 2:
                check(n == (16 if prev['errors'] or prev['ties'] > 1 else 0), 'Third request')
            if j == 3:
                expected = np.random.default_rng(100*seed+l).permutation(16) < 8
                check(mask == expected.tolist(), 'Validation sampling')
            if not n or j == 3:
                check(all(prev[k] == t[k] for k in ('next', 'errors', 'ties')), 'Unpaid change')
            else:
                check(prev['errors'] <= t['errors'] <= prev['errors']+n-t['hits'], 'Error bound')
        fees.append(fees[-1]+n)
        counts['windows'] += 1
        counts['two_action_cases'] += 16
        counts['paid'] += n
        counts['validation'] += n if j == 3 else 0
    d = z['decision']
    check((d['index'], d['n'], d['errors'], d['ties'], d['hits']) ==
          (t['next'], fees[-1], t['errors'], t['ties'], t['hits']), 'Validation verdict')
    return fees


def audit(obj: dict, r: dict, plan: tuple, batches: list, keys: dict, c: Counter) -> dict:
    _, order, hidden = plan
    rows = r['lessons']
    check([tuple(z['task']) for z in rows] == order and
          [tuple(z['task']) for z in r['sealed']] == hidden, 'Teaching and sealed split')
    check(len(r['old']) == 21 and all(len(v) == 4 for v in r['old']+[r['old_end']]),
          'Old panel coverage')
    seq = r['old']
    c['old_scores_changed'] += int(any(s != seq[0] for s in seq))
    approved, deployed, waits = [], set(), []
    for i, (z, spec) in enumerate(zip(rows, order)):
        fees = receipts(z, batches[i], obj['seed'], i, c)
        check(len(z['curve']) == 5 and len(z['release']) == 2 and len(z['track']) == 20-i
              and z['track'][0] == z['release'][0] and len(z['end']) == 5, 'Panel sizes')
        for s in z['curve']+z['release']+z['track']:
            grade(s, keys[spec][0], c)
        for s in z['end']:
            grade(s, keys[spec][1], c)
        check(z['curve'][3] == z['curve'][4], 'Validation selected a new proposal')
        d = z['decision']
        accept = d['errors']*8 <= fees[-2] and d['ties'] == 1 and d['hits'] >= 7
        expected = ('bind' if d['index'] in deployed else 'add') if accept else 'freeze'
        check(d['action'] == expected and 0 <= d['step'] < math.inf and (d['step'] > 0) == accept
              and 0 <= d['drift'] < math.inf, 'Decision')
        c[expected] += 1
        changed = any(s['actions'] != z['track'][0]['actions'] for s in z['track'])
        if accept:
            deployed.add(d['index'])
            approved.append(z)
            c['changed_registered_T'] += int(changed)
            c['candidate_vs_registered_T'] += int(z['curve'][-1] != z['release'][0])
            c['registered_terminal_TP_failure'] += int(not all(s['pass90'] for s in z['end'][:2]))
        else:
            c['changed_unregistered_T'] += int(changed)
            c['frozen_candidate_vs_release_T'] += int(z['curve'][-1] != z['release'][0])
            c['freeze_vs_prelesson_T'] += int(z['curve'][0] != z['release'][0])
        waits.append(first_pass(z, fees, True)[0])
    paid = sum(z['decision']['n'] for z in rows)
    check((paid, len(deployed), 2*len(approved)) ==
          (r['cost']['primary'], r['cost']['programs'], r['cost']['keys']), 'Deployed counts')
    for z, spec in zip(r['sealed'], hidden):
        check(len(z['end']) == 5, 'Sealed form coverage')
        for s in z['end']:
            grade(s, keys[spec][1], c)
    c['sealed_tasks'] += len(hidden)
    c['lessons'] += len(rows)
    c['students'] += 1
    return dict(pair=fmean(s['ba'] for z in r['sealed'] for s in z['end'][:2]),
                novel=fmean(s['ba'] for z in r['sealed'] for s in z['end'][2:]),
                wait=fmean(waits), paid=paid, accepted=len(approved),
                drift=max(z['decision']['drift'] for z in rows),
                old_drop=max(v-t for s in seq for v, t in zip(seq[0], s)),
                old_floor=min(map(min, seq)), old=fmean(r['old_end']),
                loss=max(z['track'][0]['ba']-s['ba'] for z in rows for s in z['track']),
                retained_changes=sum(any(s['actions'] != z['track'][0]['actions']
                                         for s in z['track']) for z in approved),
                published_floor=min(s['ba'] for z in approved for s in z['track']))


def main() -> None:
    archive = (OUT/'factor_pairs.json.gz').read_bytes()
    digest = hashlib.sha256(archive).hexdigest()
    report = json.loads((OUT/'factor_pairs.json').read_text())
    data = json.loads(gzip.decompress(archive))
    check(digest == report['sha256'] and [x['seed'] for x in data] == report['seeds']
          == list(range(8201, 8225)) and len({x['version'] for x in data}) == 1, 'Archive')
    ledger = {m: Counter() for m in ARMS}
    base = Counter()
    values = {m: [] for m in ARMS}
    strata = {pair: [] for pair in PAIRS}
    for k, obj in enumerate(data):
        seed = obj['seed']
        path = ROOT/'.external'/f'factor_pairs_{seed}.json'
        if path.exists():
            check(json.loads(path.read_bytes()) == obj, 'Archive differs from source', seed)
            base['source_files'] += 1
        plan = schedule(seed)
        strata[plan[2][0][:2]].append(k)
        batches = course(obj, plan[0], base)
        keys = {spec: tuple(rubric(panel, spec) for panel in obj['actions'])
                for spec in plan[1]+plan[2]}
        check(tuple(r['mode'] for r in obj['results']) == ARMS, 'Arm pairing')
        for r in obj['results']:
            m = r['mode']
            try:
                values[m].append(audit(obj, r, plan, batches, keys, ledger[m]))
            except ValueError as exc:
                raise ValueError((seed, m)) from exc
    check(all(len(s) == 4 for s in strata.values()), 'Four seeds per pair')
    means = {}
    for m in ARMS:
        means[m] = {k: fmean(v[k] for v in values[m]) for k in values[m][0]}
        for k, v in means[m].items():
            check(abs(report['means'][m][k]-v) < 1e-12, 'Mean', m, k)
        for pair, indices in strata.items():
            value = fmean(values[m][i]['pair'] for i in indices)
            check(abs(report['detail'][str(pair)][m]-value) < 1e-12, 'Stratum', m, pair)
        for action in ('add', 'bind', 'freeze'):
            check(report['actions'][m].get(action, 0) == ledger[m][action], 'Admission count')
    rng = np.random.default_rng(8251)
    samples = np.concatenate([rng.choice(s, (10000, 4)) for s in strata.values()], axis=1)
    intervals = {}
    check(set(report['paired']) == {f'atoms-{m}' for m in ARMS[1:]} | {'ridge-lexical'},
          'Missing paired comparison')
    for label, group in report['paired'].items():
        a, b = label.split('-')
        for k in means[a]:
            delta = np.array([l[k]-r[k] for l, r in zip(values[a], values[b])])
            simulated = delta[samples].mean(axis=1)
            interval = [float(delta.mean()), *np.quantile(simulated, [.025, .975]).tolist()]
            check(np.allclose(group[k], interval, rtol=0, atol=1e-12), 'Paired estimate', label, k)
            if k == 'pair':
                intervals[label] = interval
    totals = sum(ledger.values(), Counter())
    result = dict(status='passed', sha256=digest, seeds=report['seeds'], shared_base=base,
                  totals=totals, arms=ledger, means=means, checked_means=sum(map(len, means.values())),
                  checked_intervals=len(intervals)*len(means['atoms']), pair_intervals=intervals,
                  checked_stratum_means=6*len(ARMS), notes=[
                      'Pair archive only. The held pair is absent from all taught programs. '
                      'All four held operations and all five evaluation forms are scored.',
                      'Every stored 128-action vector regraded. Repeated process observations '
                      'and teaching tracks are not independent trials.',
                      'Old stability was measured for each arm, never assumed. A changed '
                      'registered T means at least one action differs at a later checkpoint '
                      'on the same process panel, counted once per admitted lesson.',
                      'Intervals rerun for reported core metrics using 10000 paired bootstrap '
                      'draws stratified by all six pairs, with replacement within each stratum.',
                  ], limitations=[
                      'No replay of actual logits, features, shadow alternatives, timing, '
                      'Go suffixes or order of exposure. First-query optimality, absence of '
                      'leakage and drift in continuous parameters cannot be established by logs.',
                      'Only accuracy summaries exist for the four original tasks. The observed '
                      'action-change count applies to registered combination T scores only.',
                  ])
    (OUT/'factor_pair_audit.json').write_text(json.dumps(
        result, indent=2, sort_keys=True, allow_nan=False)+'\n')
    print(dict(totals), intervals['atoms-pair'])


if __name__ == '__main__':
    main()
