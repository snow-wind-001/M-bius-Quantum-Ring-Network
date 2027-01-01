"""E38C new teacher coefficients, unseen cases, and independent exam provenance."""
from __future__ import annotations

import json
from experiments import estuary38_run as base

judge,env = base.judge,base.env
SEEDS = tuple(range(38301,38319))
BANK = env.DATA/'estuary38_general_exam.json'


def inputs() -> dict:
    return {**base.inputs(),**env.lock(('analysis/estuary38_general_plan.md',
             'experiments/estuary38_general_board.py'))}


def tasks(seed: int) -> list:
    lessons = judge.syllabus(seed)
    for _,_,_,coeff in lessons:
        coeff[2] *= 2.
    return lessons


def load() -> list:
    d = json.loads(BANK.read_bytes())
    env.require(d['inputs']==inputs() and len(d['panels'])==360,'exam source')
    return d['panels']


if __name__=='__main__':
    if not BANK.exists():
        keys = inputs()
        with env.SayuriGTPClient(*env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1) as engine:
            cases = [g for i in range(240,360) for g in judge.panel(engine,i)]
        env.require(keys==inputs(),'changed inputs')
        with BANK.open('x') as f:
            json.dump(dict(inputs=keys,panels=cases),f,separators=(',',':'))
    print(len(load()))
