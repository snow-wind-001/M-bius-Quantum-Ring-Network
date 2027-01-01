"""Separate independent student group for E21 early scan and key-only historical retention."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np

from analysis.sail_summary import paired
from experiments.estuary_scale import ROOT, run
from mqr.studies.estuary_scale_scan import ARMS, Explorer

SEEDS = range(21841,21873)
PLAN = ROOT/'analysis/estuary_scale_scan_plan.md'
OUT = ROOT/'analysis/results/estuary_scale_scan.json'


def evaluate(seed: int) -> tuple:
    seed,data = run(seed,modes=ARMS,factory=Explorer,equivalent=('joint','fifo'))
    for report in data['methods'].values():
        for op in ('compile','scan'):
            report['summary'][op] = sum(t[2]==op for t in report['flow'])
    return seed,data


def main() -> None:
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = {}
        for s,r in pool.map(evaluate,SEEDS):
            rows[s] = r
            print(s,r['methods']['joint']['summary']['deep'],flush=True)
    fields = list(rows[SEEDS[0]]['methods']['grow']['summary'])
    def group(m):
        return [r['methods'][m]['summary'] for r in rows.values()]
    means = {m:{k:np.mean([r[k] for r in group(m)]) for k in fields} for m in ARMS}
    diff = {m:{k:paired([a[k]-b[k] for a,b in zip(group('joint'),group(m))])
               for k in fields} for m in ARMS if m!='joint'}
    report = dict(plan=sha256(PLAN.read_bytes()).hexdigest(),means=means,joint_minus=diff,rows=rows)
    OUT.write_text(json.dumps(report,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
