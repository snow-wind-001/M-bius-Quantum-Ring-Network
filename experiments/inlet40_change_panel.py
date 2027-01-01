"""Blind panel used only for the direct temporal changes."""
from __future__ import annotations

import json

from experiments.sound39_panel import env, judge, inputs as parent

BANK = env.DATA/'inlet40_change_exam.json'


def inputs() -> dict:
    return {**parent(), **env.lock(('analysis/inlet40_change_plan.md','experiments/inlet40_change_panel.py'))}


def load() -> list:
    record = json.loads(BANK.read_bytes())
    env.require(record['inputs']==inputs() and len(record['panels'])==360,'exam provenance')
    return record['panels']


if __name__=='__main__':
    if not BANK.exists():
        keys = inputs()
        with env.SayuriGTPClient(*env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1) as e:
            cases = [g for i in range(1440,1560) for g in judge.panel(e,i)]
        env.require(keys==inputs(),'changed sources')
        with BANK.open('x') as f:
            json.dump(dict(inputs=keys,panels=cases),f,separators=(',',':'))
    print(len(load()))
