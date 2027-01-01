"""D4 isolation of E46's online exam, including E45's readout-training split."""
from __future__ import annotations

from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from analysis import soundings45_extra_audit as previous
from analysis import soundings45_panel_audit as prior
from analysis.strait41_audit import check
from experiments import strait46_panel as panel

OUT = panel.env.DATA / 'strait46_panel_audit.json'


def digest(path: Path) -> str:
    """Fingerprint a sealed dependency."""
    return sha256(path.read_bytes()).hexdigest()


def previous_splits() -> dict:
    """Rebuild all 15 E45 partitions before accepting the new exam."""
    previous.verify()
    splits = prior.previous()
    details = {}
    for name, indices in prior.INDICES.items():
        splits[name], details[name] = prior.verify_panel(prior.panel, name, indices)
    before = dict(data=details, **prior.overlaps(splits), prior=digest(prior.prior.OUT))
    check(before == json.loads(prior.OUT.read_bytes()), 'E45 panels did not reproduce')
    keys = previous.keys()
    splits['calibration'] = previous.validate(previous.data.load(), range(11000, 12080))
    history = dict(prior=digest(prior.OUT), shards=keys, **prior.overlaps(splits))
    check(len(splits) == 15 and keys == previous.keys()
          and history == json.loads(previous.OUT.read_bytes()), 'E45 training audit did not reproduce')
    return splits


def audit() -> dict:
    """Include each opening's first eight moves and all three scored positions."""
    splits = previous_splits()
    check(len(splits) == 15 and panel.NAME not in splits, 'incomplete partitions')
    splits[panel.NAME], details = prior.verify_panel(panel, panel.NAME, panel.INDICES)
    return dict(data=details, **prior.overlaps(splits), prior=digest(previous.OUT))


def check_inputs() -> dict:
    """Verify all 120 named comparisons, not just the count of zeroes."""
    previous.verify()
    old = json.loads(previous.OUT.read_bytes())
    record = json.loads(OUT.read_bytes())
    names = list(old['splits']) + [panel.NAME]
    pairs = {f'{a}/{b}': 0 for a, b in combinations(names, 2)}
    check(len(set(names)) == len(names) == 16 and record['prior'] == digest(previous.OUT),
          'changed previous audit')
    check(record['disjoint_pairs'] == len(pairs) == 120 and record['intersections'] == pairs,
          'bad E46 pair list')
    expected = {**old['splits'], panel.NAME: dict(openings=120, distinct_labeled_boards=1050)}
    check(record['splits'] == expected and record['data']['file_sha256'] == digest(panel.OUT),
          'changed E46 panel or split sizes')
    return record['data']


if __name__ == '__main__':
    result = audit()
    if OUT.exists():
        check(result == json.loads(OUT.read_bytes()), 'changed E46 isolation audit')
    else:
        with OUT.open('x') as out:
            json.dump(result, out, indent=1, allow_nan=False)
    print(check_inputs(), result['disjoint_pairs'])
