"""E36B development. Fix a common price using E35 source students and prior-only menus."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments import pier_engine as sim, pier_engine_score as old
from experiments.reef_engine_dev import save
from mqr.studies.cove_engine import Student
from mqr.studies.cove_engine_query import Query

OUT = sim.DATA / 'cove_engine_query_dev.json'


def main() -> None:
    raw = json.loads(sim.OUT.read_text())
    scores = []
    for seed in sim.SEEDS:
        stream = raw['streams'][str(seed)]
        state = dict(order=stream['order'], paths={k: stream['paths'][k] for k in ('common', 'plain')})
        paths, _ = old.views(seed, state)
        source = Student()
        for entry in paths['common']:
            old.point(source, entry, False)
        query = Query(source.branch('keep', seed))
        metrics = []
        for n, (j, t, _, obs) in enumerate(paths['plain']):
            if sim.old.paid(j, n % 8, 'full'):
                metrics.append(query.score(obs[t - 1]))
        assert len(metrics) == 24
        scores.append(metrics)
    result = dict(raw=sim.digest(sim.OUT), script=sim.digest(Path(__file__)),
                  scores=scores, price=float(np.median(scores)))
    print('old E35 menus', np.quantile(scores, [.05, .25, .5, .75, .95]))
    save(OUT, result)


if __name__ == '__main__':
    main()
