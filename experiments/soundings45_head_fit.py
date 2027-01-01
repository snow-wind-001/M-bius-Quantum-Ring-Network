"""E45 calibration with paired initialization and no model-selection split."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments import soundings45_head_data as data
from mqr.studies.soundings45_head import Readout, local_features

fit = data.fit
REPORT = fit.OUT/'soundings45_head_fit.json'
SEEDS = (4501,4502)
MODES = ('linear','nonlinear')


def inputs() -> dict:
    """Include fixed data extraction, source plan and per-training-set hash."""
    return {**data.inputs(), **{p.name:data.digest(p) for p in (
        Path(__file__),Path('mqr/studies/soundings45_head.py'),data.OUT)}}


def prepare(device: str) -> tuple:
    """Read training maps and E42 integer teacher signs in exactly the same order."""
    maps = torch.from_numpy(data.load()).float().to(device)
    rows = data.training_rows()
    op = torch.tensor(fit.OPS.reshape(300,100))
    labels, targets, pts = [], [], []
    for start in range(0,len(rows),360):
        group = rows[start:start+360]
        points = torch.tensor([r['points'] for r in group])
        raw = torch.tensor([r['ownership'] for r in group])
        labels.append(fit.signs(raw,points,op))
        targets.append(raw.float()/1.e6)
        pts.append(points)
    ops = (op.float()/12.).to(device)
    return (maps, local_features(maps,ops), torch.cat(targets).to(device),
            torch.cat(pts).to(device), torch.cat(labels).to(device), ops)


def checkpoint(mode: str, seed: int) -> Path:
    """Local checkpoints live outside the research tree and differ from E42 weights."""
    if mode not in MODES or seed not in SEEDS:
        raise ValueError('unknown head')
    return data.CACHE/f'{mode}_{seed}.pt'


def load(mode: str, seed: int, expected: str) -> Readout:
    """Verify model parameters before any held-out inference."""
    net = Readout(mode=='nonlinear')
    net.load_state_dict(torch.load(checkpoint(mode,seed),map_location='cpu',weights_only=True))
    if fit.old.parameters(net) != expected:
        raise ValueError('different calibration parameters')
    return net.eval()


def train(mode: str, seed: int, bundle: tuple) -> dict:
    """One 30-epoch fit. No validation, test labels or blind scores are read here."""
    start = perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    maps, local, targets, points, labels, ops = bundle
    net = Readout(mode=='nonlinear').to(maps.device)
    initial = fit.old.parameters(net)
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=30,eta_min=.0001)
    log = []
    for epoch in range(30):
        losses = []
        for part in np.split(rng.permutation(12960),72):
            ix = torch.as_tensor(part, device=maps.device)
            pred = net(maps[ix],local[ix])
            loss = fit.objective(pred,targets[ix],points[ix],labels[ix],ops)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        scheduler.step()
        log.append(float(torch.stack(losses).mean().item()))
        if (epoch+1)%10 == 0:
            print(mode,seed,epoch+1,log[-1],flush=True)
    assert np.isfinite(log).all()
    final = fit.old.parameters(net)
    path = checkpoint(mode,seed)
    if not path.exists():
        torch.save(net.state_dict(),path)
    load(mode,seed,final)
    return dict(parameters=sum(p.numel() for p in net.parameters()), initial=initial,
                final=final, losses=log, seconds=perf_counter()-start)


def main() -> None:
    data.configure()
    start = perf_counter()
    keys = inputs()
    batch = prepare('cuda')
    seconds = perf_counter()-start
    models = {f'{mode}_{seed}':train(mode,seed,batch) for seed in SEEDS for mode in MODES}
    for seed in SEEDS:
        assert models[f'linear_{seed}']['initial'] == models[f'nonlinear_{seed}']['initial']
    assert inputs()==keys
    if REPORT.exists():
        saved = json.loads(REPORT.read_bytes())
        assert saved['inputs']==keys
        for name,record in models.items():
            assert saved['models'][name]['final']==record['final']
    else:
        with REPORT.open('x') as f:
            json.dump(dict(inputs=keys,models=models,prepare_seconds=seconds,
                           peak=torch.cuda.max_memory_allocated(),
                           reserved=torch.cuda.max_memory_reserved(),torch=str(torch.__version__)),
                      f,indent=1,allow_nan=False)
    print('verified',REPORT)


if __name__ == '__main__':
    main()
