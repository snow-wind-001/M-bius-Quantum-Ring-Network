"""New full-field support and a second held-out exam. Never used by the live models."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json

from experiments.inlet40_change_panel import env, judge

TRAIN = env.DATA/'inlet40_support_train.json'
HOLD = env.DATA/'inlet40_support_hold.json'


def inputs() -> dict:
    return env.lock(('analysis/inlet40_support_plan.md','experiments/inlet40_support.py',
                     'experiments/estuary38_board.py'))


def load(path) -> list:
    record = json.loads(path.read_bytes())
    env.require(record['inputs']==inputs() and len(record['panels'])==360 and
                record['base']==(1680 if path==TRAIN else 1920),'source')
    return record['panels']


def collect(start: int) -> list:
    with env.SayuriGTPClient(*env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1) as e:
        return [g for i in range(start,start+30) for g in judge.panel(e,i)]


if __name__=='__main__':
    keys = inputs()
    with ProcessPoolExecutor(4) as pool:
        for path,start in [(TRAIN,1680),(HOLD,1920)]:
            if not path.exists():
                rows = [r for chunk in pool.map(collect,range(start,start+120,30)) for r in chunk]
                env.require(keys==inputs(),'changed dependencies')
                with path.open('x') as f:
                    json.dump(dict(inputs=keys,base=start,panels=rows),f,separators=(',',':'))
            print(path.name,len(load(path)))
