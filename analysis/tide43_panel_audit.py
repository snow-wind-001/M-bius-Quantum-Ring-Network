"""Independent legal reconstruction and D4 audit of the two E43 holdouts."""
from __future__ import annotations

from hashlib import sha256
from itertools import combinations
import json

import numpy as np

from analysis import crossing42_scale_audit as scale
from analysis.crossing42_panel_audit import validate
from analysis.strait41_audit import check, decisions, isolation
from experiments import tide43_panel as panel

OUT = panel.env.DATA / 'tide43_panel_audit.json'
INDICES = {'exam': range(8400, 8520), 'online': range(8640, 8760)}


def extra(reference: dict) -> tuple:
    """Verify each older partition including every incremental training shard."""
    old = scale.Audit(reference)
    keys = scale.data.lock()
    for start in scale.data.STARTS:
        old.append(start, keys)
    audit = old.finish()
    check(not audit['witnesses'] and audit == json.loads(scale.OUT.read_bytes()),
          'E42 split audit does not reproduce')
    return old.starts, old.boards


def overlaps(splits: dict) -> dict:
    """Check all unordered partition pairs including opening-to-labeled matches."""
    counts = isolation(splits)
    pairs = {}
    for left, right in combinations(splits, 2):
        a, b = splits[left]
        c, d = splits[right]
        pairs[f'{left}/{right}'] = len((a | b) & (c | d))
    return dict(splits=counts, disjoint_pairs=len(pairs), intersections=pairs)


def equalities(rows: list) -> list:
    """Count label pairs whose answer is unchanged when the teacher swaps sides."""
    raw = np.asarray([r['ownership'] for r in rows])
    pts = np.asarray([r['points'] for r in rows])
    sign, _, tie = decisions(raw, pts, True)
    flipped, _, _ = decisions(-raw, pts, True)
    check(np.array_equal(sign == flipped, tie), 'inconsistent tie rule')
    return tie.sum((1, 2)).tolist()


def audit() -> dict:
    """Rebuild ten partitions. Do not fit or query any student."""
    references_old = scale.references()
    splits = {('e42_'+name if name in ('exam', 'online') else name): group
              for name, group in references_old.items()}
    splits['e42_scale'] = extra(references_old)
    details = {}
    for name, indices in INDICES.items():
        path = panel.PATHS[name]
        fingerprint = sha256(path.read_bytes()).hexdigest()
        rows = panel.load(name)
        first, labeled = validate(rows, indices)
        check(sha256(path.read_bytes()).hexdigest() == fingerprint, 'changed during audit')
        splits[name] = first, labeled
        details[name] = dict(file_sha256=fingerprint, rows=len(rows),
                             plies=sum(len(r['history']) for r in rows),
                             points=sum(len(r['points']) for r in rows),
                             labeled_snapshots=len(rows)*3, shared_openings=len(first & labeled),
                             distinct_union=len(first | labeled),
                             ties_by_task=equalities(rows))
    check(len(splits) == 10, 'incomplete partitions')
    return dict(data=details, **overlaps(splits), prior=sha256(scale.OUT.read_bytes()).hexdigest())


if __name__ == '__main__':
    result = audit()
    if OUT.exists():
        check(result == json.loads(OUT.read_bytes()), 'changed panel audit')
    else:
        with OUT.open('x') as f:
            json.dump(result, f, indent=1, allow_nan=False)
    print(json.dumps(result, indent=1))
