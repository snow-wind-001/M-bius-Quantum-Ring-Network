"""Verify E42 legal trajectories and D4 isolation without loading any student."""
from __future__ import annotations

from hashlib import sha256
from itertools import combinations
import json

from analysis.strait41_audit import SPLITS, TIMES, check, isolation, replay
from experiments import crossing42_panel as panel
from experiments import strait41_data, strait41_panel, strait41_return_panel

OUT = panel.env.DATA / 'crossing42_panel_audit.json'
INDICES = {'exam': range(4320, 4440), 'online': range(4560, 4680)}


def validate(rows: list, indices: range) -> tuple:
    """Reject incidental duplicates; allow shared eighth plies within one opening."""
    starts, positions, _ = replay(rows, indices)
    shared = 0
    for j, index in enumerate(indices):
        group = rows[3*j:3*j+3]
        if TIMES[index % len(TIMES)] == 16:
            shared += 1
            for row in group[1:]:
                check(group[0]['ownership'][2] == row['ownership'][2],
                      'inconsistent repeated eighth-ply label')
    check(len(starts & positions) == shared, 'unexpected overlap with first eight')
    check(len(positions) == len(rows)*3 - 2*shared, 'unexpected within-panel duplicates')
    return starts, positions


def audit() -> dict:
    """Rebuild seven partitions, including teacher scale and candidate order checks."""
    splits = {f'e41_{part}': replay(strait41_data.load(part), indices)[:2]
              for part, indices in SPLITS.items()}
    splits['e41_alias'] = replay(strait41_panel.load(), range(3840, 3960))[:2]
    splits['e41_return'] = replay(strait41_return_panel.load(), range(4080, 4200))[:2]
    details = {}
    for part, indices in INDICES.items():
        path = panel.PATHS[part]
        fingerprint = sha256(path.read_bytes()).hexdigest()
        rows = panel.load(part)
        a, b = validate(rows, indices)
        check(fingerprint == sha256(path.read_bytes()).hexdigest(), 'changed during replay')
        splits[part] = a, b
        details[part] = dict(file_sha256=fingerprint, rows=len(rows),
                             labeled_snapshots=len(rows)*3, points=sum(len(r['points']) for r in rows),
                             plies=sum(len(r['history']) for r in rows), shared_openings=len(a & b))
    counts = isolation(splits)
    return dict(data=details, splits=counts, disjoint_pairs=len(list(combinations(splits, 2))))


if __name__ == '__main__':
    result = audit()
    if OUT.exists():
        check(result == json.loads(OUT.read_bytes()), 'changed split audit')
    else:
        with OUT.open('x') as f:
            json.dump(result, f, indent=1, allow_nan=False)
    print(json.dumps(result, indent=1))
