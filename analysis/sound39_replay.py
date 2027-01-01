"""Independently use FIFO and packet tables to replay every B and C live classroom."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json

from experiments import sound39_life as life, sound39_stream as stream


def replay(job: tuple) -> int:
    seed,choice,keys = job
    module = life if choice=='life' else stream
    record = json.loads((module.DIR/f'{seed}.json').read_bytes())
    assert record['inputs']==keys
    origin = module.warm(seed,True)
    if choice=='life':
        tasks = module.schedule(seed)[0]
        for i,t in enumerate(tasks[6:]):
            module.monitor(seed,i,t,None,record['monitor'][i])
    for policy in module.POLICIES:
        prior = record['arms'][policy]
        if choice=='life':
            life.branch(seed,policy,origin,record['monitor'],None,prior)
        else:
            stream.branch(seed,policy,origin,None,prior)
    return len(module.POLICIES)*18


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('which',choices=('life','stream'))
    parser.add_argument('--jobs',type=int,default=2,choices=range(1,5))
    args = parser.parse_args()
    keys = (life if args.which=='life' else stream).inputs()
    with ProcessPoolExecutor(args.jobs) as pool:
        print(sum(pool.map(replay,[(s,args.which,keys) for s in life.run.SEEDS])))
