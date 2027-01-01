"""Compute fixed paths once per sentence; the online reader never receives hidden labels."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.bridge_minicpm import sha256
from experiments.bridge_qwen import load_frozen, DEFAULT_MODEL
from experiments.buoy_text import DATA, ROOT
from experiments.buoy_cycle import prompts, SEEDS
from mqr.studies.buoy_loop import intervene

CACHE = DATA/'buoy_pulse.npz'


def main() -> None:
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    model,tok = load_frozen(DEFAULT_MODEL,'cuda')
    texts = prompts()
    print('count',len(texts),flush=True)
    begin = perf_counter()
    arrays,lengths,delta = [],[],[]
    for i in range(0,len(texts),12):
        data,b,h = intervene(model,tok,texts[i:i+12])
        arrays.append(data)
        lengths.extend(b)
        delta.append(h)
        if i%480==0:
            print(i,round(perf_counter()-begin,1),flush=True)
    x = np.concatenate(arrays)
    del arrays
    zero,n,_ = intervene(model,tok,texts[:8],0.)
    if np.count_nonzero(zero[:,2:]):
        raise ArithmeticError('Zero pulse changed block 22')
    check,n,_ = intervene(model,tok,texts[:8])
    error = float(np.max(np.abs(check.astype(float)-x[:len(check)])))
    if error>.02:
        raise ArithmeticError('Changing batch perturbed causal states')
    np.savez(CACHE,texts=texts,lengths=lengths,states=x)
    details = dict(shape=x.shape,cache=sha256(CACHE),seconds=perf_counter()-begin,subjects=len(SEEDS),
           questions=len(texts),zero_leak=False,different_batch_error=error,mean_response=float(np.mean(delta)),
           peak=torch.cuda.max_memory_allocated(),origin={p.name:sha256(p) for p in
                  [Path(__file__), ROOT/'mqr/studies/buoy_loop.py', ROOT/'experiments/buoy_cycle.py',
                   DEFAULT_MODEL/'model.safetensors']})
    (ROOT/'analysis/results/buoy_pulse.json').write_text(json.dumps(details,indent=2))
    print(details)


if __name__=='__main__':
    main()

