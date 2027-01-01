"""Run E38 in RAM. Write aggregate statistics and source fingerprints only."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch

from analysis.estuary38_loop_score import evaluate,panel
from experiments.berth_dialog import inputs, FINGERPRINT, require
from experiments.estuary38_loop_data import download,split
from experiments.estuary38_loop_qwen import Qwen


ROOT = Path(__file__).resolve().parents[1]
PLAN = 'analysis/estuary38_loop_plan.md'
LOCK = 'a9384f452ae5703fa23370e87116c97822d2c5369b9f10563fad2683bc70244f'
OUT = ROOT/'analysis/results/estuary38_loop.json'


def files() -> dict:
    paths = [PLAN,'analysis/estuary38_loop_score.py','experiments/estuary38_loop_woz.py',
             'experiments/estuary38_loop_data.py','experiments/estuary38_loop_qwen.py',
             'mqr/studies/estuary38_loop_woz.py','mqr/studies/relay_feedback.py',
             'experiments/bridge_minicpm.py']
    return {**inputs(),**{k:sha256((ROOT/k).read_bytes()).hexdigest() for k in paths}}


def deterministic(r: dict) -> dict:
    """Compare all source, prediction, gradient and step aggregates, ignoring wall time."""
    r.pop('seconds')
    r.pop('peak_bytes')
    r['model'].pop('seconds')
    for v in r['runs'].values():
        v.pop('seconds',None)
        v.pop('train_seconds',None)
    return r


def main(verify: bool) -> None:
    lock = files()
    require(lock[PLAN]==LOCK,'Plan changed')
    if not verify and OUT.exists():
        raise FileExistsError('Use --verify')
    torch.set_num_threads(1)
    torch.manual_seed(38071)
    torch.backends.cuda.matmul.allow_tf32 = False
    text,tags,streams,natural,meta = split(download())
    require(meta['split']=='9c393be73f36490a82511284e6f33e2ea452357a8ff5d3b4088008a029181f4c','Split')
    data = panel(tags,streams,natural,'cuda')
    seconds = sorted({i for v in data[:3] for i in v[...,1].reshape(-1).tolist()})
    print('Fresh records',meta,'Second events',len(seconds),flush=True)
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    reader = Qwen(text,seconds).reader()
    result = evaluate(reader,data)
    require(not any(p.grad is not None for p in reader.engine.base.parameters()),'Base gradient')
    require(lock==files(),'Moving sources')
    result.update(data=meta,input_files=lock,model=reader.engine.stats,source=FINGERPRINT,
                  peak_bytes=torch.cuda.max_memory_allocated(),seconds=perf_counter()-start)
    if verify:
        require(deterministic(result)==deterministic(json.loads(OUT.read_bytes())),'Replay differs')
        print('Full E38 replay matched')
    else:
        with OUT.open('x') as fp:
            json.dump(result,fp,indent=2,allow_nan=False)
            fp.write('\n')
        print('Locked primary',result['passed'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
