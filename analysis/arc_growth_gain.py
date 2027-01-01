"""Post hoc familywise held gains, forgetting diagnostics and allocation measurements."""

from hashlib import sha256
import json
from math import log, sqrt
from pathlib import Path
import tracemalloc

import numpy as np

from analysis.arc_growth_check import FOCUS, SUMMARY, closed
from experiments import arc_growth as first
from experiments import arc_growth_trim as second
from experiments.arc_growth_games import stream
from experiments.arc_growth_trim_games import get

DEST = SUMMARY.with_name('arc_growth_gain.json')
# Cover every distinct predictor pair and teacher program in all four panels.
ERROR = sqrt(2*log(4*72*72*71/.05)/1536)


def diagnostics(paths: list, truth: list, table: np.ndarray, method: str) -> tuple:
    counts = dict(gains=0, certified=0, valid_growth=0, growth_certified=0,
                  regression=0, certified_loss=0, stayed=0, revisits=0)
    peak = []
    old = []
    retained = []
    owned = 3 if method in ('dense', 'pool', 'reserve', 'queue') else 1
    for j, (row, target) in enumerate(zip(paths, truth)):
        before, after = row[:2]
        for idx, (route, previous, baseline) in enumerate(old):
            assert table[route, previous] == baseline
            peak[idx] = max(peak[idx], baseline - table[after, previous])
            counts['revisits'] += 1
        if target >= 0:
            if before != after:
                gain = (table[after, target]-table[before, target])/1536
                counts['gains'] += 1
                counts['certified'] += int(gain > ERROR)
                counts['regression'] += int(gain < 0)
                counts['certified_loss'] += int(gain < -ERROR)
                if len(row[2]) > owned:
                    counts['valid_growth'] += 1
                    counts['growth_certified'] += int(gain > ERROR)
            else:
                counts['stayed'] += 1
            if j < len(paths)-1:
                peak.append(0)
                old.append((after, target, table[after, target]))
                retained.append(table[after, target]/1536)
        owned = len(row[2])
    return counts, np.mean(peak)/1536, np.mean(retained)


def allocations(exp, data: tuple, method: str, table: np.ndarray) -> int:
    """Trace one student's actions, excluding environment arrays and the exam matrix."""
    tracemalloc.start()
    baseline = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    if exp is first:
        run = exp.cohort(data, first.CONFIG[method], table)
    else:
        run = exp.student(data, method, table)
    peak = tracemalloc.get_traced_memory()[1]-baseline
    assert len(run[0]) == 12
    tracemalloc.stop()
    return peak


def group(exp) -> tuple:
    data = json.loads(exp.RESULT.read_bytes())
    panel = (stream if exp is first else get)(exp.PANEL)
    arms = first.CONFIG if exp is first else second.POLICIES
    source = exp.inputs(exp.SEEDS[0], first.load() if exp is first else second.read())
    results, memory = {}, {}
    for name, cfg in arms.items():
        answers = closed(panel, cfg.mode)
        table = np.count_nonzero(answers[:, :, None] == panel[3][:, None, :], axis=0)
        rows = [diagnostics(s['paths'][name], s['program'], table, name)
                for s in data['students'].values()]
        counts = {k: sum(r[0][k] for r in rows) for k in rows[0][0]}
        results[name] = dict(**counts, archived_loss=0., old=np.mean([r[2] for r in rows]),
                             overwrite_loss=np.mean([r[1] for r in rows]))
        memory[name] = allocations(exp, source, name, table)
    if exp is first:
        ratios = []
        for s in data['students'].values():
            for j in FOCUS:
                base = s['paths']['no_prior'][j]
                experienced = s['paths']['growth'][j]
                if base[-1] >= .8*1536 and experienced[-1] >= .8*1536 and base[-2] < .8*1536:
                    fast = 0 if experienced[-2] >= .8*1536 else experienced[4]
                    ratios.append((base[4]-fast)/base[4])
        results['paired_transfer'] = dict(n=len(ratios), mean=np.mean(ratios))
    return results, memory


def main() -> None:
    base, memory = group(first)
    extra, cost = group(second)
    result = dict(sources={p.name: sha256(p.read_bytes()).hexdigest()
                           for p in (SUMMARY, Path(__file__))},
                  simultaneous_margin=ERROR, first=base, second=extra)
    if DEST.exists():
        old = json.loads(DEST.read_bytes())
        old.pop('peak_bytes')
        assert old == result
    else:
        with DEST.open('x') as f:
            json.dump(dict(result, peak_bytes=dict(first=memory, second=cost)), f, indent=2)
    print(ERROR, base['growth'], extra['trim'])


if __name__ == '__main__':
    main()
