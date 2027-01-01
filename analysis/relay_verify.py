"""Recount E6 waiting times, protected scores and paid windows from saved trajectories."""
from __future__ import annotations

from collections import defaultdict
import json
from math import isclose
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parent/'results'


def data(study: str) -> dict:
    return json.loads((RESULTS/f'relay_{study}.json').read_text())


def check(observed, expected) -> None:
    if observed != expected and not (isinstance(observed, (int, float))
                                     and isinstance(expected, (int, float))
                                     and isclose(observed, expected, rel_tol=0., abs_tol=1e-12)):
        raise ValueError(f'Mismatch: {observed!r} versus {expected!r}')


def audit_wait() -> int:
    raw = data('online')
    curves = defaultdict(list)
    for row in raw['rows']:
        arm, phases = row['arm'], row['phases']
        check(sum(len(p['hits']) for p in phases)*16, row['cost']['labels'])
        curve = phases[-2]['curve']
        hit = next((i*16 for i, score in enumerate(curve) if score >= .8), None)
        check(hit, phases[-2]['n80'])
        check(row['metrics']['passed'], int(hit is not None))
        check(row['metrics']['wait'], 64 if hit is None else hit)
        curves[arm].append(hit)
        for step in row['updates']:
            if step['slack'] is not None and step['slack'] < -1e-8:
                raise ValueError('Negative protected slack')
    for arm, hits in curves.items():
        check(len(hits), 64)
        check([sum(h is not None and h <= i for h in hits) for i in range(0, 65, 16)],
              raw['summary'][arm]['hit_curve'])
    return len(raw['rows'])


def audit_budget(name: str) -> int:
    raw = data(name)
    summary = raw['summary'] if name == 'budget' else raw['comparisons']['fixed']
    totals = defaultdict(list)
    for r in raw['records']:
        arm = r['arm']
        paid = []
        for tr in r['traces']:
            if name == 'budget':
                n = 4 if arm == 'fixed' else 3 if arm == 'three_windows' else 2
                cap = next((i for i, w in enumerate(tr, 1) if i >= n
                            and w['paid_hits'] is not None and w['paid_hits'] >= 14), 4)
                mask = [j < cap for j in range(4)]
            else:
                skip = 1 if 'novel' in arm else 3 if 'three' in arm else -1
                mask = [j != skip for j in range(4)]
            for asked, window in zip(mask, tr, strict=True):
                check(window['paid_hits'], window['offline_hits'] if asked else None)
                check(len(window['actions']), 16)
            paid.append(16*sum(mask))
        check(paid, r['paid'])
        check(256+sum(paid), r['cost']['labels'])
        check(16*len(r['updates']), sum(paid))
        end, t = r['end'], r['track']
        joint = (min(s[0] for s in end) >= .8 and min(s[-1] for s in t[2:]) >= .8
                 and all(min(s) >= .8 and s[0]-min(s) <= .05 for s in t[:2]))
        robust = joint and min(min(s[3:]) for s in end) >= .8
        values = dict(new=sum(paid), joint=int(joint), robust=int(robust),
                      new_heldout=mean(x for s in end[2:] for x in s[3:]))
        for k, v in values.items():
            check(r['metrics'][k], v)
            totals[arm, k].append(v)
    for (arm, k), values in totals.items():
        check(len(values), 64)
        check(mean(values), summary[arm][k]['mean'])
    return len(raw['records'])


def audit_request() -> dict:
    raw = data('request')
    totals = defaultdict(list)
    paid = cases = 0
    for r in raw['records']:
        count = 0
        arm = r['policy'] + ('' if r['prior'] else '_plain')
        primary, correct, both = [], [], []
        for i, phase in enumerate(r['phases']):
            new = i in (2, 5, 6, 7)
            cost = 0
            for j, w in enumerate(phase):
                check(w['move'], [1 if x >= 0 else -1 for x in w['scores']])
                take = (not new or j != 1 or r['policy'] == 'full' or
                        (r['policy'] == 'active' and sum(abs(x) >= .35 for x in w['scores']) < 14))
                check(take, w['request'])
                cost += 16*int(take)
                count += 16*(int(take)+int(new))
                check(count, w['paid'])
                if new:
                    check(w['correct'], w['offline'] if take else None)
                    check(w['terminal'], 16)
                    cases += 16
                    correct.extend(w['offline'])
                    both.extend(x*y for x, y in zip(w['offline'], w['correct2'], strict=True))
            if new:
                primary.append(cost)
        check(len(both), 256)
        check(primary, r['paid'])
        check(count, r['cost']['labels']+r['metrics']['pending'])
        old = [r['tracks'][i] for i in (0, 1, 3, 4)]
        loss = max(s[0]-min(s) for s in old)
        joint = loss <= .05 and min(map(min, old)) >= .8 and min(s[0] for s in r['end']) >= .8
        strict = joint and min(map(min, r['end'])) >= .8
        for k, v in dict(paid=count, both=mean(both), first=mean(correct), worst=loss,
                         joint=int(joint), strict=int(strict)).items():
            check(v, r['metrics'][k])
            totals[arm, k].append(v)
        paid += count
    for (arm, k), values in totals.items():
        check(len(values), 16)
        check(mean(values), raw['summary'][arm][k])
    return dict(students=len(raw['records']), paid=paid, two_action_cases=cases)


def main() -> None:
    summary = dict(online=audit_wait(), budget=audit_budget('budget'),
                   diverse=audit_budget('diverse'), request=audit_request())
    gate = data('consolidate_validate')['gate']
    check(gate['pass_all'], all(gate['tests'].values()))
    check(gate['deployed'], False)
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
