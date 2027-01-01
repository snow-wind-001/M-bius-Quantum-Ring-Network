"""Check the paraphrase receipts and separate new-task from follow-up costs."""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from statistics import fmean

import numpy as np

OUT = Path(__file__).resolve().parent / 'results'


def require(ok: bool, label: str) -> None:
    if not ok:
        raise ValueError(label)


def read(kind: str) -> tuple[list, dict]:
    block = json.loads((OUT/'compose_summary.json').read_text())[kind]
    raw = (OUT/f'compose_{kind}.json.gz').read_bytes()
    require(hashlib.sha256(raw).hexdigest() == block['digest'], 'Digest')
    data = json.loads(gzip.decompress(raw))
    require(len(data) == len(block['seeds']), 'Seed count')
    return data, block


def aliases() -> dict:
    """Reconstruct threshold decisions from votes. Alternate individual actions are absent."""
    data, block = read('alias')
    rows = Counter()
    per_arm = {}
    for name, size in [('zero', 0), ('separate', 8), ('random', 8), ('all', 16)]:
        panel = []
        for record, seed in zip(data, block['seeds']):
            require(record['seed'] == seed, 'Alias order')
            arms = record['result']
            arm = arms[name]
            seq = arm['logs']
            expected = [t['rule'] for t in arms['all']['logs']]
            require(sorted(expected) == list(range(8, 20)), 'Twelve new rules')
            require([t['rule'] for t in seq] == (expected if size else []), 'Teacher order')
            for item, full in zip(seq, arms['all']['logs']):
                a, y, votes = (np.asarray(item[k]) for k in ('actions', 'targets', 'votes'))
                mask = y != 0
                require(a.shape == y.shape == (16,) and np.isin(a, [-1, 1]).all(), 'Action batch')
                require(np.isin(y, [-1, 0, 1]).all() and mask.sum() == item['paid'] == size
                        and np.array_equal(y[mask], np.asarray(full['targets'])[mask]), 'Rewards')
                require((a == y).sum() == item['correct'] == votes[item['before']], 'Before vote')
                require(np.all((0 <= votes) & (votes <= size)) and
                        int(votes.argmax()) == item['candidate'], 'Vote counts')
                high, next_high = sorted(votes, reverse=True)[:2]
                passed = high >= .875*size and high >= next_high+2
                require(item['status'] == ('bound' if passed else 'insufficient'), 'Gate')
                rows[name] += 1
            require(arm['paid'] == size*12, 'Charge')
            require(len(arm['end']) == 16 and all(x[0] == y[0] for x, y in
                    zip(arm['end'], arms['zero']['end'])), 'Original standard outputs')
            scores = np.array(arm['end'])[4:, :, 1]
            require(scores.shape == (12, 3) and np.all((0 <= scores) & (scores <= 1)), 'Scores')
            metrics = dict(zip(('standard', 'seen', 'unseen'), scores.mean(axis=0).tolist()))
            metrics.update(joint=int(scores[:, 1].min() >= .8),
                           bound=sum(t['status'] == 'bound' for t in seq), paid=size*12)
            require(all(abs(arm[k]-v) < 1e-10 for k, v in metrics.items()), 'Alias means')
            panel.append(metrics)
        per_arm[name] = {k: fmean(z[k] for z in panel) for k in panel[0]}
        require(all(abs(block['means'][name][k]-v) < 1e-10 for k, v in per_arm[name].items()),
                'Alias summary')
    return dict(checked_windows=rows, means=per_arm)


def first(lesson: dict, threshold: float = .80) -> tuple[int, int, int]:
    """Return first observed hit window, primary and secondary charges before that hit."""
    pos = next((j for j, v in enumerate(lesson['curve']) if v >= threshold), None)
    if pos is None:
        # Right-censor using the maximum possible 64 primary + 64 follow labels.
        return 5, 64, 64
    def paid(field: str) -> int:
        return sum(sum(t != 0 for t in r[field]) for r in lesson['trace'][:pos])
    main, aux = paid('bought'), paid('follow')
    if threshold == .80:
        require(main + aux == lesson['hit'], 'Wait record')
    return pos, main, aux


def delays() -> dict:
    data, block = read('reserve')
    pairs = []
    stricter = []
    pre = {key: Counter() for key in ('reserve', 'reset')}
    early, late = [], []
    actions = Counter()
    for seed, arms in zip(block['seeds'], data):
        a = {row['mode']: row for row in arms}
        new = a['reserve']['lessons'][4:]
        reset = a['reset']['lessons'][4:]
        require(len(new) == len(reset) == 12 and all(t['seed'] == seed for t in arms), 'Pair')
        for j, (x, y) in enumerate(zip(new, reset)):
            require(x['rule'] == y['rule'] and x['axis'] == y['axis'], 'Rule')
            require(x['hit'] is not None and y['hit'] is not None, 'Unexpected miss, revise analysis')
            pairs.append([first(x), first(y)])
            stricter.append([first(x, .90), first(y, .90)])
            for arm, item in [('reserve', x), ('reset', y)]:
                if item['hit'] == 0:
                    pre[arm][item['rule']] += 1
            if j < 3 or j >= 9:
                (early if j < 3 else late).append((x['primary'], x['paid']-x['primary']))
            actions[x['decision']['operation']] += 1
    rows = np.array(pairs)
    # Descriptive post-hoc subgroup only. The start score is affected by earlier training.
    both_below = np.all(rows[:, :, 0] != 0, axis=1)
    groups = {}
    for name, mask in [('all', np.ones(len(rows), dtype=bool)), ('both_below', both_below)]:
        group = dict(n=int(mask.sum()))
        for i, arm in enumerate(('reserve', 'reset')):
            pos, primary, aux = rows[mask, i].T
            group[arm] = dict(primary=float(primary.mean()), follow=float(aux.mean()),
                              cumulative=np.cumsum(np.bincount(pos, minlength=5)).tolist())
        groups[name] = group
    rows90 = np.array(stricter)
    sensitivity = {}
    for i, arm in enumerate(('reserve', 'reset')):
        pos, primary, aux = rows90[:, i].T
        sensitivity[arm] = dict(primary=float(primary.mean()), total=float((primary+aux).mean()),
                                cumulative=np.cumsum(np.bincount(pos, minlength=6)[:5]).tolist(),
                                missed=int((pos == 5).sum()))
    return dict(actions=actions, already_passing_by_rule=pre, exploratory_n90=sensitivity,
                early=np.mean(early, axis=0).tolist(),
                late=np.mean(late, axis=0).tolist(), groups=groups)


if __name__ == '__main__':
    result = dict(status='passed', alias=aliases(), costs=delays(),
                  scope='Receipt consistency only. Alternate votes, held-out predictions and '
                        'chronology not replayed. The both-below subgroup is post-treatment.')
    (OUT/'compose_diagnostics.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(result['alias']['checked_windows'], result['costs'])
