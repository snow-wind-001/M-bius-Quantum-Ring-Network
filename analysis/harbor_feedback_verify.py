"""Recompute E34b aggregate claims from stored counters. No network or weights needed."""
from __future__ import annotations

import json
from pathlib import Path
from hashlib import sha256

import numpy as np

DIR = Path(__file__).resolve().parent


def verify() -> dict:
    """Check archived counts, independent paired intervals, and post hoc scaling estimates."""
    read = lambda name: json.loads((DIR / 'results' / (name + '.json')).read_text())
    main, prev, extra = map(read, ('harbor_feedback', 'harbor_real', 'harbor_feedback_scale'))
    assert main['plan'] == sha256((DIR/'harbor_feedback_plan.md').read_bytes()).hexdigest()
    assert main['split'] == prev['coverage']['split'] == extra['split']
    assert main['model'] == prev['encoder']['checkpoint']
    assert main['students'] == 12 and main['n_test'] == 144
    assert main['target_labels'] == [48, 96] and main['old_labels'] == 96
    counts = main['right']
    summary = {}
    for name, vector in counts.items():
        assert len(vector) == 12 and all(0 <= z <= 12 for z in vector)
        assert sum(vector) == main['sum_right'][name]
        ref = counts['live_transfer_' + name[-1]]
        flips = main['changed_vs_live_transfer'][name]
        assert len(flips) == 12
        for t, s, m in zip(vector, ref, flips):
            # In a binary problem each changed action flips correctness.
            assert abs(t-s) <= m <= min(t+s, 24-t-s) and (m+t-s) % 2 == 0
        summary[name] = [sum(vector), sum(flips), sum(s>=10 for s in vector)]
    draws = np.random.default_rng(3404).integers(12, size=(10000, 12))
    for name, values in main['paired_pp'].items():
        left, right = name.split('_minus_')
        d = np.subtract(counts[left], counts[right])
        ci = np.percentile(d[draws].sum(1)*100/144, [2.5, 97.5])
        np.testing.assert_allclose(values, [d.sum()*100/144, *ci], atol=1.e-11)
    for name, old in main['old'].items():
        if name.startswith('sealed'):
            key, mode, budget = name.split('_')
            assert old == main['old']['source'+key[-1]+'_'+mode]
    for rep in main['groups']:
        assert rep['encoding']['cache_rel'] < 1.e-4
        assert min(rep['gradient']['live']) > 0.
        assert rep['gradient']['cut'][:2] == [0., 0.]
        assert rep['gradient']['cut'][2] > 0.
        for item in rep['updates'].values():
            norms = np.array(item['grad_norm'])
            assert norms.shape == (4, 3) and np.isfinite(norms).all()
    raw = extra['per_student']
    pulses = sorted(map(float, raw), reverse=True)
    assert pulses == [.05, .025, .0125, .00625] and extra['support'] == 96
    disp = np.array([np.mean(raw[str(key)], axis=0) for key in pulses])
    exponents = np.log2(disp[:-1]/disp[1:])
    return dict(correct_flips_and_passes=summary, distances=disp.tolist(),
                empirical_exponents=exponents.tolist())


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
