"""Reconstruct the two E44 holdouts and audit them jointly with E41–E43."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import time

from analysis import tide43_panel_audit as prior
from analysis.crossing42_panel_audit import validate
from analysis.strait41_audit import check
from experiments import quay44_panel as panel

OUT = panel.env.DATA / 'quay44_panel_audit.json'
INDICES = {'exam': range(9000, 9120), 'online': range(9240, 9360)}


def verify_panel(source, name: str, indices: range) -> tuple:
    """Verify the scripted histories, condition labels and original file identity."""
    path = source.PATHS[name]
    fingerprint = sha256(path.read_bytes()).hexdigest()
    rows = source.load(name)
    first, labeled = validate(rows, indices)
    check(sha256(path.read_bytes()).hexdigest() == fingerprint, 'changed during audit')
    details = dict(file_sha256=fingerprint, rows=len(rows),
                   plies=sum(len(r['history']) for r in rows),
                   points=sum(len(r['points']) for r in rows),
                   labeled_snapshots=len(rows)*3, shared_openings=len(first & labeled),
                   distinct_union=len(first | labeled), ties_by_task=prior.equalities(rows))
    return (first, labeled), details


def previous() -> dict:
    """Require an exact reconstruction of the E43 audit, including the 81 E42 shards."""
    references = prior.scale.references()
    splits = {('e42_' + name if name in ('exam', 'online') else name): group
              for name, group in references.items()}
    splits['e42_scale'] = prior.extra(references)
    details = {}
    for name, indices in prior.INDICES.items():
        splits[name], details[name] = verify_panel(prior.panel, name, indices)
    rebuilt = dict(data=details, **prior.overlaps(splits),
                   prior=sha256(prior.scale.OUT.read_bytes()).hexdigest())
    check(len(splits) == 10 and rebuilt == json.loads(prior.OUT.read_bytes()),
          'E43 audit does not reproduce')
    return {('e43_' + name if name in prior.INDICES else name): group
            for name, group in splits.items()}


def audit(wait: int = 0) -> dict:
    """Compare all 66 unordered pairs under eight rotations and reflections."""
    deadline = time.monotonic() + wait
    splits = previous()
    details = {}
    for name, indices in INDICES.items():
        while wait and not panel.PATHS[name].exists():
            if time.monotonic() >= deadline:
                raise FileNotFoundError(panel.PATHS[name])
            time.sleep(2)
        splits[name], details[name] = verify_panel(panel, name, indices)
    check(len(splits) == 12, 'incomplete partitions')
    return dict(data=details, **prior.overlaps(splits), prior=sha256(prior.OUT.read_bytes()).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--wait', type=int, default=0, help='max seconds for unfinished panel files')
    result = audit(cli.parse_args().wait)
    if OUT.exists():
        check(result == json.loads(OUT.read_bytes()), 'changed panel audit')
    else:
        with OUT.open('x') as f:
            json.dump(result, f, indent=1, allow_nan=False)
    print(result['data'], result['disjoint_pairs'])
