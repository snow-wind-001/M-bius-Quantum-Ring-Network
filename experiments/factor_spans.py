"""Order reversal and complete pair exclusion on unseen E8 students."""
from __future__ import annotations

import argparse
import json

import numpy as np

from experiments.factor_online import ROOT, TASKS, course, inputs, run, version
from experiments.factor_pairs import schedule
from mqr.studies.factor_span import Augmented
from mqr.studies.relay_student import Query

ARMS = ('ordered', 'pooled', 'lexical', 'singles', 'random', 'flat')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    s = parser.parse_args().seed
    event, forms = inputs()
    base, prefix, batches, _, _, a, b = course(s, event, forms)
    order, held = schedule(s)
    data = base, prefix, batches, order, held, a, b
    obj = dict(seed=s, version=version(), prefix=prefix, gate=base.search.selected,
               base_cost=base.cost(), results=[], actions=[a[0].tolist(), b[0].tolist()],
               prefixes=[[ep.moves[:, :4].tolist() for ep in batch] for batch in batches])
    with np.load(ROOT/'.external/factor_span.npz', allow_pickle=False) as d:
        saved = dict(d)
    for arm in ARMS:
        x = saved[arm if arm != 'flat' else 'ordered']
        seq = [Query(vec, float(bias), float(scale))
               for vec, bias, scale in zip(x, saved['bias'], saved['scale'])]
        cues = {spec:seq[k::24] for k, spec in enumerate(TASKS)}
        rec = run(s, 'flat' if arm == 'flat' else 'factor', data, event, forms, cues,
                  dev=False, factory=Augmented)
        rec['mode'] = arm
        obj['results'].append(rec)
    (ROOT/'.external'/f'factor_spans_{s}.json').write_text(
        json.dumps(obj, allow_nan=False, separators=(',', ':')))
    print(s, 'complete', flush=True)


if __name__ == '__main__':
    main()
