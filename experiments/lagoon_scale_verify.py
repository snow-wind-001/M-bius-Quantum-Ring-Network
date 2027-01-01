"""Offline E24 checks of all ledgers and exhaustive symbol-space conjugacy."""
from hashlib import sha256
import json
from math import log, log2

from experiments.lagoon_scale import ROOT, SEEDS, LIMIT, course, run
from mqr.studies.lagoon_scale import REQUIRES, rotate
from mqr.studies.lagoon_scale_pack import spin

TARGET = ROOT/'analysis/results/lagoon_scale_verify.json'


def verify() -> dict:
    hashes = {}
    cohorts = {}
    checked = 0
    for suffix in ('', '_pack', '_prior'):
        name = 'lagoon_scale'+suffix
        path = ROOT/f'analysis/results/{name}.json'
        study = json.loads(path.read_bytes())
        hashes[name] = sha256(path.read_bytes()).hexdigest()
        if sha256((ROOT/f'analysis/{name}_plan.md').read_bytes()).hexdigest() != study['plan']:
            raise ValueError('Study protocol changed')
        if suffix == '_pack' and study['source'] != hashes['lagoon_scale']:
            raise ValueError('Mismatched comparison group')
        if len(study['rows']) != 32:
            raise AssertionError('Missing student')
        cohorts[suffix] = study
        for seed, row in study['rows'].items():
            tasks = course(int(seed))
            for m, obj in row['methods'].items():
                ledger = obj['ledger']
                s = obj['summary']
                if len(ledger) != len(tasks) or sum(t['paid'] for t in ledger) != s['paid']:
                    raise ValueError('Invalid teaching cost')
                if m not in ('packed8', 'fifo32') and s['peak'] > 10:
                    raise AssertionError('Budget overflow')
                if m != 'evict4' and (s['loss'] or s['displaced'] or s['cold']):
                    raise AssertionError('Lost protected behavior')
                previous = 0
                for t, task in zip(ledger, tasks):
                    checked += 1
                    if t['target'] != task.code or t['key'] != task.key:
                        raise AssertionError('Bad task pairing')
                    if m != 'evict4' and previous & ~t['mask']:
                        raise AssertionError('Replaced a protected address')
                    previous = t['mask']
                    if task.code is not None and t['n80'] != (t['paid'] if t['joint'] >= .8 else LIMIT+1):
                        raise AssertionError('Missing failure')
                    if t['code'] is not None:
                        if int(REQUIRES[t['code']]) & ~t['mask'] or t['score'] < log(128.) or t['gain'] < 2:
                            raise AssertionError('Uncertified registration')
                    elif t['paid'] != LIMIT:
                        raise AssertionError('Premature freeze')
    for seed, main in cohorts['']['rows'].items():
        packed = cohorts['_pack']['rows'][seed]
        assert main['stream'] == packed['stream']
        for key in ('trace', 'ledger'):
            for other in ('slots4', 'shear4'):
                assert main['methods']['ring4'][key] == main['methods'][other][key]
            assert main['methods']['packed5'][key] == packed['methods']['phase5'][key]
    for row in cohorts['_prior']['rows'].values():
        for key in ('trace', 'ledger'):
            assert row['methods']['phase'][key] == row['methods']['both'][key]
    for p in range(101):
        for q in range(101):
            x, y = (2*p-101 if p else 0), (2*q-101 if q else 0)
            for phase in range(4):
                a, b = spin(p, q, phase)
                i, j = (2*a-101 if a else 0), (2*b-101 if b else 0)
                assert (i+j, i-j) == rotate(x+y, x-y, phase)
    seed = SEEDS[0]
    _, repeated = run(seed)
    original = cohorts['']['rows'][str(seed)]
    assert repeated['stream'] == original['stream']
    for m, obj in repeated['methods'].items():
        assert all(obj[k] == original['methods'][m][k] for k in ('ledger', 'trace'))
    return dict(hashes=hashes, decisions=checked, symbol_rotations=4*101**2,
                raw_bits=sum(log2(i) for i in range(35, 51)), replayed_seed=seed)


if __name__ == '__main__':
    TARGET.write_text(json.dumps(verify(), indent=2)+'\n')

