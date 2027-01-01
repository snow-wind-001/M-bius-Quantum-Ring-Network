"""Reconstruct 15 partitions before testing the E45 temporal readouts."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import time

from analysis import soundings45_panel_audit as panels
from analysis.crossing42_panel_audit import validate
from experiments import soundings45_extra as data

OUT = data.env.DATA/'soundings45_extra_audit.json'


def keys() -> dict:
    """The training program uses only this manifest, without loading exam data."""
    return {str(s):sha256((data.PATH/f'{s}.json').read_bytes()).hexdigest() for s in data.STARTS}


def verify() -> None:
    """Validate references and all 105 disjoint pairs before awarding scores."""
    panels.check_inputs()
    obj = json.loads(OUT.read_bytes())
    assert obj['prior'] == sha256(panels.OUT.read_bytes()).hexdigest()
    assert obj['shards'] == keys()
    assert len(obj['splits']) == 15 and obj['splits']['calibration']['openings'] == 1080
    assert obj['disjoint_pairs'] == len(obj['intersections']) == 105
    assert not any(obj['intersections'].values())


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument('--wait',type=int,default=0)
    end = time.monotonic()+cli.parse_args().wait
    splits = panels.previous()
    details = {}
    for name,indices in panels.INDICES.items():
        splits[name],details[name] = panels.verify_panel(panels.panel,name,indices)
    prior = dict(data=details,**panels.overlaps(splits),
                 prior=sha256(panels.prior.OUT.read_bytes()).hexdigest())
    assert prior == json.loads(panels.OUT.read_bytes())
    print('rechecked', prior['disjoint_pairs'],flush=True)
    for s in data.STARTS:
        while not (data.PATH/f'{s}.json').exists():
            if time.monotonic() >= end:
                raise FileNotFoundError(s)
            time.sleep(2)
    fixed = keys()
    rows = data.load()
    splits['calibration'] = validate(rows,range(11000,12080))
    stats = dict(prior=sha256(panels.OUT.read_bytes()).hexdigest(),
                 shards=fixed,**panels.overlaps(splits))
    assert fixed == keys()
    if OUT.exists():
        assert stats == json.loads(OUT.read_bytes())
    else:
        with OUT.open('x') as f:
            json.dump(stats,f,indent=1,allow_nan=False)
    verify()
    print(stats['splits']['calibration'],stats['disjoint_pairs'])


if __name__=='__main__':
    main()
