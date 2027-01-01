"""Reconstruct E45's held-out panels and verify D4 isolation from E41–E44."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import combinations
import json
import time

from analysis import quay44_panel_audit as prior
from analysis.quay44_panel_audit import verify_panel
from analysis.strait41_audit import check
from analysis.tide43_panel_audit import overlaps
from experiments import soundings45_panel as panel

OUT = panel.env.DATA / 'soundings45_panel_audit.json'
INDICES = {'exam': range(9600, 9720), 'online': range(9840, 9960)}


def previous() -> dict:
    """Reproduce all 12 E44 partitions, including the 81 extra training shards."""
    splits = prior.previous()
    details = {}
    for name, indices in prior.INDICES.items():
        splits[name], details[name] = verify_panel(prior.panel, name, indices)
    rebuilt = dict(data=details, **overlaps(splits), prior=sha256(prior.prior.OUT.read_bytes()).hexdigest())
    check(len(splits) == 12 and rebuilt == json.loads(prior.OUT.read_bytes()),
          'E44 audit does not reproduce')
    return {('e44_' + name if name in prior.INDICES else name): group
            for name, group in splits.items()}


def audit(wait: int = 0) -> dict:
    """Check first-eight and labeled boards jointly over all 91 partition pairs."""
    deadline = time.monotonic() + wait
    splits = previous()
    details = {}
    for name, indices in INDICES.items():
        while wait and not panel.PATHS[name].exists():
            if time.monotonic() >= deadline:
                raise FileNotFoundError(panel.PATHS[name])
            time.sleep(2)
        splits[name], details[name] = verify_panel(panel, name, indices)
    check(len(splits) == 14, 'incomplete partitions')
    return dict(data=details, **overlaps(splits), prior=sha256(prior.OUT.read_bytes()).hexdigest())


def check_inputs() -> dict:
    """Check the sealed partition names, pair list and fingerprints before grading."""
    table = json.loads(OUT.read_bytes())
    old = prior.OUT.read_bytes()
    names = [('e44_' + name if name in prior.INDICES else name)
             for name in json.loads(old)['splits']] + list(INDICES)
    pairs = {f'{a}/{b}': 0 for a, b in combinations(names, 2)}
    check(len(names) == len(set(names)) == 14 and len(pairs) == table['disjoint_pairs'] == 91
          and table['intersections'] == pairs and set(table['splits']) == set(names),
          'invalid split audit')
    check(sha256(old).hexdigest() == table['prior'], 'changed earlier audit')
    keys = {k: sha256(p.read_bytes()).hexdigest() for k, p in panel.PATHS.items()}
    check(keys == {k: row['file_sha256'] for k, row in table['data'].items()},
          'unaudited panel files')
    return keys


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--wait', type=int, default=0, help='max seconds for unfinished panel files')
    result = audit(cli.parse_args().wait)
    if OUT.exists():
        check(result == json.loads(OUT.read_bytes()), 'changed panel audit')
    else:
        with OUT.open('x') as f:
            json.dump(result, f, indent=1, allow_nan=False)
    check_inputs()
    print(result['data'], result['disjoint_pairs'])
