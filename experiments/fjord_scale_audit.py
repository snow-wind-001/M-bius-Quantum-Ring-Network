"""Offline E22 ledger checks. Do not re-train or feed the reconstructed teacher into a learner."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analysis.sail_summary import paired
from experiments.fjord_scale import OUT as SOURCE, PLAN, school
from experiments.fjord_scale_return import OUT as FOLLOW, PLAN as FOLLOW_PLAN, STAGES, schedule
from mqr.studies.fjord_scale import STEPS, masses
from mqr.studies.fjord_scale_return import components, local_masses

OUT = SOURCE.with_name('fjord_scale_audit.json')


def read(data: Path, protocol: Path, curriculum) -> dict:
    rows = json.loads(data.read_bytes())
    if sha256(protocol.read_bytes()).hexdigest() != rows['plan']:
        raise AssertionError('Plan mismatch')
    for seed, record in rows['rows'].items():
        _, blocks = curriculum(int(seed))
        expected = {seq[0].key: seq[0].code() for phase, seq in blocks if phase == 'new'}
        for name, arm in record['methods'].items():
            ledger = arm['ledger']
            if sum(row['paid'] for row in ledger) != arm['summary']['paid']:
                raise AssertionError('Purchase mismatch')
            for row in ledger:
                if row['target'] != expected[row['name']]:
                    raise AssertionError('Unexpected identity')
                if row['target'] is not None:
                    if row['n80'] != (row['paid'] if row['joint'] >= .8 else STEPS + 1):
                        raise AssertionError('Mismatched censoring')
                if row['code'] is not None:
                    if row['log_e'] < np.log(64.) or row['gain'] < 2:
                        raise AssertionError('Evidence gate was bypassed')
                    if row['code'] >= 64 and row['relative'] < 2:
                        raise AssertionError('Dominance gate was bypassed')
            if arm['summary']['loss'] != 0. and name != 'cold':
                raise AssertionError('A continuously protected route lost performance')
    return rows['rows']


def compare(rows: dict, reference: str) -> dict:
    counts, relative, gaps = Counter(), [], []
    for record in rows.values():
        methods = record['methods']
        a, b = methods['local']['ledger'], methods[reference]['ledger']
        if len(a) != 40 or len(b) != 40:
            raise AssertionError('Missing new tasks')
        delta = 0
        for x, y in zip(a, b):
            if x['name'] != y['name']:
                raise AssertionError('Not a paired lesson')
            d = x['n80']-y['n80']
            delta += d
            counts['win' if d < 0 else 'tie' if d == 0 else 'lose'] += 1
            if max(x['n80'], y['n80']) <= STEPS:
                relative.append(1.-x['n80']/y['n80'])
        gaps.append(delta/40)
    return dict(counts=counts, both=len(relative), relative=float(np.mean(relative)),
                students_faster=sum(v < 0 for v in gaps), paired_n80=paired(gaps))


def inspect_graph(rows: dict) -> dict:
    """Address evidence before each new query, using only previously accepted program IDs."""
    points = []
    for row in rows.values():
        saved = set()
        for i, entry in enumerate(row['methods']['local']['ledger']):
            ids = np.array([entry['target']], np.int16)
            local = local_masses(ids, saved, 'transfer')[0]
            global_prior = masses(ids, saved, 'transfer')[0]
            stage = next(k for k, (a, b) in STAGES.items() if a <= i < b)
            points.append((stage, i, len(components(saved)), local/global_prior))
            if entry['code'] is not None:
                saved.add(entry['code'])
    def count(selected):
        return dict(n=len(selected), split=sum(q[2] > 1 for q in selected),
                    up=sum(int(q[3] > 1.+1.e-10) for q in selected),
                    down=sum(int(q[3] < 1.-1.e-10) for q in selected),
                    mean_ratio=float(np.mean([q[3] for q in selected])))
    result = {stage: count([p for p in points if p[0] == stage]) for stage in STAGES}
    for i in (12, 24, 36, 37, 38, 39):
        result[str(i+1)] = count([p for p in points if p[1] == i])
    return result


def main() -> None:
    source = read(SOURCE, PLAN, school)
    follow = read(FOLLOW, FOLLOW_PLAN, schedule)
    matched = []
    for row in source.values():
        methods = row['methods']
        if methods['transfer']['ledger'][:9] == methods['flat']['ledger'][:9]:
            matched.append(methods['transfer']['summary']['X_n80']-
                           methods['flat']['summary']['X_n80'])
    report = dict(source_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
                  return_sha256=sha256(FOLLOW.read_bytes()).hexdigest(),
                  identical_source=dict(n=len(matched), n80=paired(matched)),
                  contrasts={k: compare(follow, k) for k in ('flat', 'global', 'restart')},
                  graph=inspect_graph(follow))
    OUT.write_text(json.dumps(report, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    main()

