"""E6. Repeated and distinct questions in the same 96-answer budget."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.relay_budget import OUT, load_inputs, material, study, summarize

BASE = {'fixed': (2, 4), 'first_three': (2, 'first_three'),
        'novel': (2, 'novel'), 'novel_plain': (0, 'novel')}
ALIGNED = {'aligned_fixed': (2, 4), 'aligned_novel': (2, 'novel'),
           'aligned_first_three': (2, 'first_three')}


def main() -> None:
    event, p = load_inputs()
    records = []
    for seed in range(6901, 6933):
        data = material(seed, event)
        for axis in (0, 1):
            for arms, align in ((BASE, False), (ALIGNED, True)):
                records.extend(study(seed, axis, p['cue'], data, arms=arms, align=align))
    files = [Path(__file__), Path('analysis/relay_diverse_plan.md'), Path('experiments/relay_budget.py'),
             Path('mqr/studies/relay_route.py'), Path('mqr/studies/relay_student.py')]
    for r in records:
        if r['metrics']['new'] != (128 if r['arm'].endswith('fixed') else 96):
            raise RuntimeError('Form or payment mismatch')
    result = dict(sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
                  comparisons={ref: summarize(records, BASE | ALIGNED, ref, 6914)
                               for ref in ('fixed', 'first_three', 'aligned_fixed', 'novel_plain', 'aligned_first_three')},
                  records=records)
    (OUT/'relay_diverse.json').write_text(json.dumps(result, allow_nan=False, separators=(',', ':')))
    for k, a in result['comparisons']['fixed'].items():
        print(k, {n: round(v['mean'], 5) for n, v in a.items()})


if __name__ == '__main__':
    main()
