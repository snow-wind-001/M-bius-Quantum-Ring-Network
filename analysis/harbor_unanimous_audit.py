"""Post hoc E13 audit. Physical first-black coordinates and paid verdicts, without a learner."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from experiments.stride_arena import _prefix

HOME = Path(__file__).resolve().parent


def require(ok: bool) -> None:
    if not ok:
        raise ArithmeticError('Unanimity receipt inconsistency')


def physical(seed: int, rule: list) -> list[bool]:
    """Compute all 32 first-action labels from generated move points only."""
    def result(row: list) -> bool:
        votes = [row[4*(j//2)] % 10 >= 5 if j % 2 else row[4*(j//2)] >= 50 for j in rule[:3]]
        return (len(set(votes)) == 1) == (rule[3] > 0)
    return [result(row) for row in _prefix(seed)]


def inspect(study: dict) -> dict:
    """Recompute bills, paid verdicts and first-window program failures among N80 hits."""
    require([r['seed'] for r in study['runs']] == list(range(15302, 15333)))
    counts = {k:Counter() for k in ('train', 'before', 'after', 'no_law', 'reset')}
    for student in study['runs']:
        offset = 660000000+10000*(student['seed']-15301)
        for arm, stats in counts.items():
            require(len(student[arm]) == 8)
            for j, row in enumerate(student[arm]):
                t, trace = j+(0 if arm == 'train' else 8), row['trace']
                require(t == row['t'] and student['ids'][t] == row['key'] and len(trace) == 12)
                expected = student['expected'][t]
                require((abs(expected)-1) % 7 == 1)
                n = m = 0
                for window, receipt in enumerate(trace):
                    ids = receipt['ids']
                    require(len(ids) in (0, 2) and sorted(set(ids)) == ids and all(0 <= i < 32 for i in ids))
                    target = physical(offset+12*t+window, student['rules'][t])
                    issued = int(receipt['issued'], 16)
                    correct = [bool((issued >> (31-i)) & 1) == y for i,y in enumerate(target)]
                    require(receipt['online'] == sum(correct) and [correct[i] for i in ids] == receipt['verdict'])
                    if window < 8:
                        n += len(ids)
                    else:
                        m += len(ids)
                        require(receipt['code'] == trace[7]['code'])
                    require(n == receipt['n'] and m == receipt['m'])
                require(row['paid'] == n+m and row['teach'] == n and row['monitor'] == m)
                require(row['identified'] == (row['proposal'] == expected))
                stats.update(lessons=1, paid=n+m, correct_proposal=int(row['identified']))
                first = trace[0]['code']
                require((row['after2'] >= .8) == (row['n80'] == 2))
                if first == expected:
                    stats['first_exact'] += 1
                if row['n80'] == 2:
                    stats['first_hit'] += 1
                    if first != expected:
                        stats['first_hit_wrong'] += 1
                        if ((abs(first)-1)//7 == (abs(expected)-1)//7 and first*expected > 0
                                and (abs(first)-1) % 7 == 0):
                            stats['first_hit_wrong_and3'] += 1
                k = next((r['n'] for r in trace[:8] if r['code'] == expected), 18)
                stats['exact_by16'] += int(k <= 16)
                stats['sum_exact_cap18'] += k
    for arm, stats in counts.items():
        require(stats['paid'] == study['summary']['means'][arm]['sums']['paid'])
        for field in ('first_exact','first_hit','first_hit_wrong','first_hit_wrong_and3'):
            stats.setdefault(field, 0)
    return counts


def main() -> None:
    raw = (HOME/'results/harbor_unanimous.json').read_bytes()
    out = dict(archive=sha256(raw).hexdigest(), post_hoc=True, counts=inspect(json.loads(raw)))
    print(out)
    (HOME/'results/harbor_unanimous_audit.json').write_text(json.dumps(out, indent=2)+'\n')


if __name__ == '__main__':
    main()
