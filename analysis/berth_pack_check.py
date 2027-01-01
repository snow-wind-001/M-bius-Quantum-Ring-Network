"""Independent checks on the E37 costs, vote relaxation and public scoring convention."""
from __future__ import annotations

from hashlib import sha256
import json
import random

import numpy as np

from analysis import berth_pack_latency as bench
from experiments import berth_pack as trial
from mqr.studies.berth_pack import BLOCK, BYTES, PATTERNS
from mqr.studies.cove_student import votes


def check_costs(d: dict) -> dict:
    fields = ('decisions','paid','migrated','later','later_active','later_labels','later_decisions',
              'blind','new_hits','resumed','differences','archived','rechecked','original_tests')
    refused = []
    grand = dict.fromkeys(fields, 0)
    for name, rows in d['groups'].items():
        summary = d['summary'][name]
        seeds = trial.a.SEEDS if name.startswith('a') else trial.c.SEEDS
        assert len(rows) == len(seeds)
        for key in fields:
            count = sum(row[key] for row in rows)
            assert count == summary[key]
            grand[key] += count
        for seed, row in zip(seeds, rows, strict=True):
            assert len(row['saved']) == 18 and row['resumed'] == 18
            assert row['blind'] == 512*18 and row['rechecked'] == 512*171
            assert row['differences'] == 0 and row['max_old'] < 1.e-11
            totals = np.zeros(4)
            old_pages, archived = 0, 0
            for k, state in enumerate(row['saved'], start=1):
                original, shared, packed, snap = state
                pages, age = divmod(k, 6)
                routing = original % BLOCK
                assert routing in (8,16,24)
                assert shared == BLOCK*(pages+bool(age)) + 4*k+routing
                residual = packed - (4*k+routing+age*(BYTES+1)+BLOCK*bool(age))
                if not age:
                    if residual-old_pages == BLOCK:
                        refused.append((name, seed, k))
                    else:
                        assert residual-old_pages == BYTES*6
                    old_pages = residual
                assert residual == old_pages
                released, extra = divmod(BLOCK*pages-residual, BLOCK-BYTES*6)
                assert extra == 0 and 0 <= released <= pages
                archived += released*512*6
                assert snap > packed
                totals += state
            assert packed < original and totals[2] < totals[0]
            assert archived == row['archived']
            assert row['pages']['retired'] == released
        states = np.asarray([r['saved'] for r in rows])
        np.testing.assert_array_equal(states[:,-1].mean(0),summary['last'])
        np.testing.assert_array_equal(states.sum(1).mean(0),summary['cumulative'])
    assert refused == [('c_audit',36306,12)]
    return dict(totals=grand, refused=refused)


def legal_votes() -> int:
    """Test the single-address relaxation against every raw spatial distance 0..sqrt(162)."""
    dist = np.unique(np.hypot.outer(np.arange(10),np.arange(10)))
    dif = np.unique((dist[:, None]-dist).ravel())
    assert np.min(np.abs(dif[dif!=0])) / 3 >= 1/(6*np.sqrt(162))
    count = 0
    for sign, source in zip((-1,0,1),PATTERNS):
        allowed = {r.tobytes() for r in source}
        # Check a log-feature, a count feature and the zero branch.
        for value in (np.log1p(100)-np.log(100), .5, 4.):
            x = np.empty((len(dif),12))
            x[:, :6] = sign*value
            x[:, 6:] = dif[:,None]
            h = votes(x,0)[:,:,:,0].reshape(-1,52)
            assert all(row.tobytes() in allowed for row in h)
            count += len(dif)
    return count


def teacher_sample() -> int:
    """Independent scalar grader versus the vectorized labels in the new panel."""
    rng = random.Random(trial.DECK)
    truths = [w for s in trial.a.SEEDS for _, w in trial.a.schedule(s)]
    truths += [w for s in trial.c.SEEDS for _, w in trial.c.b.schedule(s,'shift')[0]]
    checks = 0
    for i in range(16):
        b = trial.a.go.prefix(rng)
        for _ in range(2*i):
            b.play(trial.a.go.menu(b, rng, 1)[0])
        pair = trial.a.go.menu(b, rng, 2)
        x = trial.a.go.raw(b,pair,[b.move_history[-j] for j in trial.a.go.LAGS])
        for truth in truths:
            assert trial.answers(x[None],truth)[0] == trial.a.label(b,pair,truth)
            checks += 1
    return checks


def main() -> None:
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    data = json.loads(trial.OUT.read_bytes())
    assert data['inputs'] == trial.inputs()
    record = json.loads(bench.OUT.read_bytes())
    assert record['stamp']['result'] == sha256(trial.OUT.read_bytes()).hexdigest()
    assert record['summary'] == bench.describe(record['data'])
    print(check_costs(data))
    print('Distance cases',legal_votes(),'independent labels',teacher_sample())


if __name__ == '__main__':
    main()
