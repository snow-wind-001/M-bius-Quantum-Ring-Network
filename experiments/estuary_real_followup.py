"""E21. Prospective purchase floor and paid posterior carry across later review sessions."""
from __future__ import annotations

from hashlib import sha256
import json

import numpy as np

from experiments.estuary_real import (
    FROZEN, FROZEN_SHA, Group, OUT, ROOT, checked, evaluate, interval, partitions,
    prepare, roles, source, table,
)

PLAN = ROOT / 'analysis/estuary_real_followup_plan.md'
LOCK = '646083791406a126c758d845519004a91414dc677a99ccc20d9efe40cd5e9a25'
OUTPUT = ROOT / 'analysis/results/estuary_real_followup.json'
ARMS = ('floor', 'same_reset', 'all_reset', 'all_carry', 'no_past', 'original')


def sessions(c: Group, users: dict, stop: int, seed: int) -> list:
    """Read only the next unused time interval, skipping every previous boundary tie."""
    groups = []
    prev = c
    for i in range(5):
        available = []
        after = {}
        for uid, _, _, end in prev.rows[-1][:, -1]:
            u = users[uid]
            available.append(u[(u[:, 3] > end) & (u[:, 3] < stop)])
            after[uid] = end
        nxt = Group.make([available], seed+i, set())
        checked(all(t > after[uid] for uid, _, _, t in nxt.rows[0][:, 0]), 'overlap')
        groups.append(nxt)
        prev = nxt
    return groups


def replay(start: Group, later: list, p: np.ndarray, probes: np.ndarray,
           cuts: np.ndarray, fee: int) -> tuple:
    initial = evaluate(start, p, .5, probes, cuts)
    checked(initial['stats']['paid'] == fee, 'initial receipts')
    floor = np.array([-np.inf, -np.inf, cuts[-1]])
    result = []
    saved = {name: [initial['archive'].copy()] for name in ARMS}
    prev_ids = start.rows[0][:, 0, 0]
    state = dict.fromkeys(ARMS, initial['history'])
    base, enrolled = {}, set()
    for j, c in enumerate(later):
        rows = {}
        index = {uid: i for i, uid in enumerate(prev_ids)}
        ids = c.rows[0][:, 0, 0]
        m = len(c.recall)
        idx = [index[uid] for uid in ids]
        if j == 0:
            base = dict(users=len(idx), paid=int(initial['bill'][idx].sum()),
                        assessment=12*len(idx), all_arms=12*len(idx))
        enrolled.update(ids)
        for name in ARMS:
            policy = 'all' if name.startswith('all_') else 'active' if name == 'original' else 'uniform'
            config = cuts if name == 'original' else floor
            rho = 0. if name.endswith('reset') else .5
            past = state[name][idx] if name != 'no_past' else None
            v = evaluate(c, p, rho, probes, config, policy, revisit=True, previous=past)
            state[name] = v['history']
            # Keep snapshots, immutable, while the next task changes active state.
            v['archive'].flags.writeable = False
            saved[name].append(v['archive'])
            v['role_brier'] = roles(v['brier'], c.task)
            v['role_recall'] = roles(v['recall'], c.recall)
            rows[name] = v
        for name in ('same_reset', 'no_past'):
            checked(np.array_equal(rows[name]['mask'], rows['floor']['mask']), 'bill changed')
        result.append((ids, m, rows))
        prev_ids = ids
    checked(len(enrolled) == base['users'], 'returning person mismatch')
    base['archive_bytes_per_session'] = saved['floor'][0][0].nbytes
    return result, base


def summarize(data: list, seed: int) -> dict:
    ids = np.concatenate([x[0] for x in data])
    recall = np.concatenate([x[0][:x[1]] for x in data])
    all_users, i = np.unique(ids, return_inverse=True)
    rec_users, j = np.unique(recall, return_inverse=True)
    rng = np.random.default_rng(seed)
    n, m = len(all_users), len(rec_users)
    w = rng.multinomial(n, np.ones(n)/n, 5000)/n
    wr = rng.multinomial(m, np.ones(m)/m, 5000)/m

    def person(x: np.ndarray, inverse: np.ndarray) -> np.ndarray:
        return np.bincount(inverse, weights=x) / np.bincount(inverse)

    matrix, means = {}, {}
    for name in ARMS:
        vs = [item[2][name] for item in data]
        paid = np.concatenate([v['bill'] for v in vs])
        blind = np.concatenate([v['brier'] for v in vs])
        revisit = np.concatenate([v['recall'] for v in vs])
        matrix[name] = dict(entry=person(np.concatenate([v['initial'] for v in vs]), i),
                            first=person(blind[:, 0], i), second=person(blind[:, 1], i),
                            third=person(blind[:, 2], i), pooled=person(blind[:, 1:].mean(1), i),
                            recall=person(revisit.mean(1), j), fees=person(paid.sum(1), i),
                            last_change=person(paid[:, 2]-paid[:, 1], i))
        for field, inverse in [('role_brier', i), ('role_recall', j)]:
            ordered = np.concatenate([v[field] for v in vs])
            for role, col in enumerate(ordered.T, 3):
                matrix[name][f'{field}_{role}'] = person(col, inverse)
        means[name] = dict(paid=int(paid.sum()), fees=[person(x, i).mean() for x in paid.T],
                           max_drift=max(v['stats']['protected_drift'] for v in vs),
                           **{k: v.mean() for k, v in matrix[name].items() if k != 'fees'})
    paired = {}
    for name in ARMS[1:]:
        paired[name] = {k: interval(matrix['floor'][k]-x, wr if 'recall' in k else w)
                        for k, x in matrix[name].items()}
    gate = bool(paired['same_reset']['pooled'][2] < 0. and paired['all_reset']['pooled'][2] < .002)
    return dict(users=n, reviews=m, sessions=len(ids), recall_sessions=len(recall),
                counts=np.bincount(np.bincount(i)).tolist(), means=means, paired=paired,
                fee_change=interval(matrix['floor']['last_change'], w),
                assessment=6*(len(ids)+len(recall)), pass_quality=gate)


def main() -> None:
    checked(sha256(PLAN.read_bytes()).hexdigest() == LOCK and
            sha256(FROZEN.read_bytes()).hexdigest() == FROZEN_SHA, 'plans')
    original = json.loads(OUT.read_text())
    groups, x, rates, probes, _ = prepare()
    p = table(x, rates, .75, 0.)
    cuts = np.array(original['development']['curves'][2]['cuts'])
    checked(original['frozen'] == FROZEN_SHA and np.isclose(cuts[-1], .0012425496692913733),
            'bad calibration')
    r, _ = source()
    order = r[np.lexsort((r[:, 1], r[:, 3], r[:, 0]))]
    users = {u[0, 0]: u for u in np.split(order, np.flatnonzero(np.diff(order[:, 0]))+1)}
    late = min(u[0, 3] for u in partitions(r)[2])
    out = dict(plan=LOCK, main=original['frozen'])
    items, seed_cost = [], []
    for idx, label in enumerate(('earlier', 'later')):
        c = groups[idx+2]
        stop = late if idx == 0 else int(r[:, 3].max())+1
        seq = sessions(c, users, stop, 21300+10*idx)
        fee = original[label]['averages']['student']['paid']
        records, base = replay(c, seq, p, probes, cuts, fee)
        out[label] = summarize(records, 21800+idx)
        out[label]['initial'] = base
        out[label]['calendar'] = [g.bounds for g in seq]
        out[label]['sizes'] = [g.n for g in seq]
        seed_cost.append(base['paid'])
        items.extend(records)
    pool = summarize(items, 21802)
    checked(pool['users'] == 225 and pool['sessions'] == 576, 'coverage')
    out['pooled'] = pool
    shared = original['ledger']['shared']
    first_cost = original['pooled']['averages']['student']['paid']
    out['ledger'] = dict(shared=shared, old_receipts=sum(seed_cost),
                         new_start_without_old_receipts=shared+pool['means']['all_reset']['paid'],
                         full_prior_experiment_and_followup=shared+first_cost+pool['means']['floor']['paid'],
                         totals_on_returners={a: shared+sum(seed_cost)+v['paid']
                                              for a, v in pool['means'].items()},
                         assessment_on_returners=pool['assessment']+12*pool['users'],
                         both_experiments_distinct_records=shared+original['ledger']['assessment']+
                         original['ledger']['union_of_personal_all_arms']+pool['assessment']+
                         12*pool['sessions'])
    print(pool['means']['floor'], pool['fee_change'], pool['pass_quality'])
    for name, diffs in pool['paired'].items():
        print(name, diffs['pooled'], diffs['entry'], diffs['first'])
    OUTPUT.write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
