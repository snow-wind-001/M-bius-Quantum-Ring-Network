"""Read-only E30 audit of the strict first-transfer score from paid action receipts."""
from __future__ import annotations

import json

import numpy as np

from experiments import tidal_engine as sim
from experiments.dune_engine import AT, DATA, TEXTFILE, digest, require
from experiments.reef_engine_dev import save
from experiments.tidal_engine_score import Exam, OUT, observe, run


def main() -> None:
    raw = json.loads(sim.OUT.read_text())
    saved = json.loads(OUT.read_text())
    require(digest(sim.OUT) == saved['archive'] and raw['inputs'] == sim.inputs(), 'E30 manifest')
    keys = json.loads(TEXTFILE.read_text())['keys']
    nets = sim.nets()
    exam = Exam(raw['panels'], nets, keys)
    arms = ('shared', 'demo', 'frozen', 'matched', 'split')
    students = {a: [] for a in arms}
    for seed in sim.SEEDS:
        stream = raw['streams'][str(seed)]
        observations = {k:[observe(g['history'][:t], e['pair'], nets)
                           for g in games for t, e in zip(AT, g['events'], strict=True)]
                        for k, games in stream['games'].items()}
        for arm in arms:
            row = run(stream, arm, observations, exam)
            course = row['curves'][2]
            target = 1-row['source']
            require(all(ch[1] == target for ch in course), 'family')
            values = np.array([exam.values(ch) for ch in course])
            strict = values[:, exam.strict[target]].mean(1)
            entry = saved['trials'][arm][len(students[arm])]['courses'][2]
            require(np.array_equal(strict, entry['curve']), 'course')
            students[arm].append(dict(seed=seed, probability=target == 0, pre=strict[0],
                                      end=strict[-1], half=values[-1].mean(), paid=len(strict)-1,
                                      total=sum(row['fees']), reached=bool(np.any(strict >= .8))))
    report = {}
    for arm, rows in students.items():
        agg = {key:float(np.mean([r[key] for r in rows]))
               for key in ('pre', 'end', 'half', 'paid', 'total')}
        agg['reached'] = sum(r['reached'] for r in rows)
        agg['free'] = sum(r['pre'] >= .8 for r in rows).item()
        for name, cond in [('probability', True), ('distance', False)]:
            agg[name] = float(np.mean([r['end'] for r in rows if r['probability'] == cond]))
        for field, name in (('end','end'), ('pre','pre'), ('half','end_half')):
            require(abs(agg[field]-saved['estimates'][arm][name]['both'][0]) < 1.e-12, 'estimate')
        report[arm] = agg
    result = dict(raw=digest(sim.OUT), derived=digest(OUT), strict=exam.strict.sum(1).tolist(),
                  demonstrations=saved['demonstrations'], report=report, students=students)
    save(DATA/'arc_engine_e30.json', result)
    print(report)


if __name__ == '__main__':
    main()
