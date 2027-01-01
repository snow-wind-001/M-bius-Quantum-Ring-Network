"""E42. Paired training on frozen E41 data. No access to the new panels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments import strait41_fit as old
from experiments.inlet40_change import OPS
from mqr.studies.crossing42_rank import Comparison, objective, signs
from mqr.studies.strait41_space import SYMMETRY, transform

OUT = old.data.env.DATA
CACHE = Path.home()/'.cache/mqr-crossing42'
MODES = ('rank','joint','shape')


def inputs(mode: str) -> dict:
    files = ['analysis/crossing42_plan.md','experiments/crossing42_fit.py',
             'mqr/studies/crossing42_rank.py','experiments/inlet40_change.py',
             'mqr/studies/arc_engine.py']
    if mode == 'shape':
        files.append('mqr/studies/crossing42_shape.py')
    return {**old.provenance(), **{k:old.digest(old.data.env.ROOT/k) for k in files},
            old.OUT.name:old.digest(old.OUT)}


def checkpoint(mode: str, seed: int, device: str, expected: str) -> Comparison:
    net = Comparison(mode=='joint')
    net.load_state_dict(torch.load(CACHE/f'{mode}_{seed}.pt', map_location='cpu', weights_only=True))
    if old.parameters(net) != expected:
        raise ValueError('mismatched weights')
    return net.eval().to(device)


def train(mode: str, seed: int, bundle: tuple, reference: dict) -> dict:
    x, target, pts, labels, ops = bundle
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if x.is_cuda:
        torch.cuda.reset_peak_memory_stats()
    net = Comparison(mode=='joint').to(x.device)
    initial = old.parameters(net)
    count = sum(p.numel() for p in net.parameters())
    assert reference['initial'] == initial and reference['parameters'] == count
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60, eta_min=.0001)
    log = []
    start = perf_counter()
    for epoch in range(60):
        losses = []
        for idx in np.split(rng.permutation(len(x)), 36):
            r = rng.integers(8, size=len(idx))
            ids = torch.as_tensor(SYMMETRY[r], device=x.device)
            inv = torch.as_tensor(INVERSE[r], device=x.device)
            a, b = transform(x[idx], target[idx], ids)
            loc = inv.gather(-1, pts[idx])
            loss = objective(net(a), b, loc, labels[idx], ops)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        scheduler.step()
        log.append(float(torch.stack(losses).mean().item()))
        if (epoch+1)%10 == 0:
            print(mode, seed, epoch+1, round(log[-1], 6), round(perf_counter()-start, 2))
    assert np.isfinite(log).all()
    final = old.parameters(net)
    path = CACHE/f'{mode}_{seed}.pt'
    if path.exists():
        checkpoint(mode, seed, 'cpu', final)
    else:
        torch.save(net.state_dict(), path)
    return dict(initial=initial, final=final, parameters=count, seconds=perf_counter()-start,
                peak=torch.cuda.max_memory_allocated() if x.is_cuda else None, losses=log)


INVERSE = SYMMETRY.argsort(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('modes', nargs='+', choices=MODES)
    parser.add_argument('--device', choices=('cuda','cpu'), default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    CACHE.mkdir(parents=True, exist_ok=True)
    original = json.loads(old.OUT.read_bytes())
    assert original['inputs'] == old.provenance()
    keys = {mode:inputs(mode) for mode in args.modes}
    rows = old.data.load('train')
    print('encode', len(rows))
    plain, target = old.encode(rows, check_fifo=True)
    pts = torch.tensor([r['points'] for r in rows])
    labels = signs(torch.tensor([r['ownership'] for r in rows]), pts, torch.tensor(OPS.reshape(300,100)))
    ops = torch.tensor(OPS.reshape(300,100), dtype=torch.float32)/12.
    shared = tuple(a.to(args.device) for a in (target,pts,labels,ops))
    for mode in args.modes:
        t = perf_counter()
        if mode == 'shape':
            from mqr.studies.crossing42_shape import enrich
            x = torch.tensor(np.stack([enrich(a) for a in plain.numpy()]))
        else:
            x = plain
        encode = perf_counter()-t
        package = (x.to(args.device),*shared)
        models = {str(seed):train(mode, seed, package, original['models'][f'full_{seed}'])
                  for seed in old.SEEDS}
        assert inputs(mode) == keys[mode]
        path = OUT/f'crossing42_fit_{mode}.json'
        if path.exists():
            previous = json.loads(path.read_bytes())
            assert previous['inputs'] == keys[mode]
            for name,data in models.items():
                assert previous['models'][name]['final'] == data['final']
        else:
            with path.open('x') as f:
                json.dump(dict(models=models,mode=mode,inputs=keys[mode],device=args.device,
                               extra_encoding=encode,torch=str(torch.__version__)),f,
                          indent=1,allow_nan=False)


if __name__ == '__main__':
    main()
