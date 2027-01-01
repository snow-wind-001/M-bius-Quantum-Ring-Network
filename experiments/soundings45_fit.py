"""Train matched residuals on fresh Go histories, without importing either holdout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments import crossing42_scale as scale, soundings45_extra as data
from experiments.crossing42_predict import Predictor, fit
from mqr.studies.crossing42_shape import enrich
from mqr.studies.soundings45_readout import Difference, FrozenReadout, features

OUT = fit.OUT/'soundings45_fit.json'
CACHE = Path.home()/'.cache/mqr-soundings45'
MODES = ('point','pair')


def dependencies() -> dict:
    """Fingerprint only training inputs and code. Do not import evaluation data."""
    files = ('analysis/soundings45_readout.md','analysis/soundings45_plan.md',
             'experiments/soundings45_fit.py','mqr/studies/soundings45_readout.py',
             'experiments/crossing42_predict.py','analysis/results/crossing42_fit_more.json')
    keys = {**scale.inputs('more'),**data.lock(),**data.env.lock(files)}
    for start in data.STARTS:
        path = data.PATH/f'{start}.json'
        keys[str(path.relative_to(data.env.ROOT))] = fit.old.digest(path)
    return keys


def prepare(rows: list, device: str) -> tuple:
    """Original candidate order and fixed integer labels, independent of augmentation."""
    x = np.stack([enrich(fit.old.tape.encode(r['history'])) for r in rows])
    raw = torch.tensor([r['ownership'] for r in rows])
    pts = torch.tensor([r['points'] for r in rows])
    ops = torch.tensor(fit.OPS.reshape(300,100))
    labels = fit.signs(raw,pts,ops)
    return tuple(t.to(device) for t in (torch.from_numpy(x),raw.float()/1.e6,
                                        pts,labels,ops.float()/12.))


@torch.no_grad()
def encode(net: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Cache one seed's eight orientations on the training set alone."""
    values = torch.empty((len(x),8,3,49,10,10),device=x.device)
    ids = torch.tensor(fit.SYMMETRY.reshape(-1),device=x.device)
    for start in range(0,len(x),30):
        batch = x[start:start+30]
        flat = batch.reshape(len(batch),3,32,100)[...,ids]
        rotated = flat.reshape(len(batch),3,32,8,10,10).permute(0,3,1,2,4,5)
        h = features(net,rotated.reshape(-1,3,32,10,10))
        values[start:start+len(batch)] = h.reshape(len(batch),8,3,49,10,10)
    return values


def restore(name: str, seed: int, device: str, expected: str) -> Difference:
    module = Difference(name)
    module.load_state_dict(torch.load(CACHE/f'{name}_{seed}.pt',map_location='cpu',weights_only=True))
    data.env.require(fit.old.parameters(module)==expected,'mismatched readout')
    return module.eval().to(device)


class Paired(Predictor):
    """Compute E45 endpoints with exactly the original D4 and public board interface."""

    def __init__(self, name: str, device: str = 'cpu'):
        if name not in MODES:
            raise ValueError(name)
        super().__init__('more',device)
        saved = json.loads(OUT.read_bytes())
        data.env.require(saved['inputs']==dependencies(),'mismatched readout dependencies')
        for i,s in enumerate(fit.old.SEEDS):
            item = saved['models'][f'{name}_{s}']
            data.env.require(self.fingerprints[str(s)]==item['base'],'mismatched base')
            head = restore(name,s,device,item['final'])
            self.networks[i] = FrozenReadout(self.networks[i],head).eval()
            self.fingerprints[f'head_{s}'] = item['final']


def fit_one(seed: int, name: str, h: torch.Tensor, bundle: tuple) -> dict:
    x, target, points, labels, ops = bundle
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    head = Difference(name).to(x.device)
    initial = fit.old.parameters(head)
    opt = torch.optim.AdamW(head.parameters(),lr=.002,weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=24,eta_min=.0001)
    start = time.perf_counter()
    losses = []
    for epoch in range(24):
        values = []
        for index in np.split(rng.permutation(len(h)),36):
            r = rng.integers(8,size=len(index))
            ids = torch.as_tensor(fit.SYMMETRY[r],device=x.device)
            inv = torch.as_tensor(fit.INVERSE[r],device=x.device)
            z = h[index,r]
            loc = inv.gather(-1,points[index])
            t = target[index].gather(-1,ids[:,None].expand(-1,3,-1))
            loss = fit.objective(head(z),t,loc,labels[index],ops)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            values.append(loss.detach())
        scheduler.step()
        losses.append(float(torch.stack(values).mean()))
        if (epoch+1)%6 == 0:
            print(seed,name,epoch+1,losses[-1],flush=True)
    assert np.isfinite(losses).all()
    final = fit.old.parameters(head)
    path = CACHE/f'{name}_{seed}.pt'
    if not path.exists():
        torch.save(head.state_dict(),path)
    restore(name,seed,'cpu',final)
    return dict(initial=initial,final=final,parameters=sum(p.numel() for p in head.parameters()),
                steps=24*36,seconds=time.perf_counter()-start,losses=losses)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait',type=int,default=0)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args = parser.parse_args()
    end = time.monotonic()+args.wait
    device = args.device
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    CACHE.mkdir(parents=True,exist_ok=True)
    for s in data.STARTS:
        while not (data.PATH/f'{s}.json').exists():
            if time.monotonic() >= end:
                raise FileNotFoundError(s)
            time.sleep(2)
    keys = dependencies()
    old = json.loads((fit.OUT/'crossing42_fit_more.json').read_bytes())
    data.env.require(old['inputs']==scale.inputs('more'),'training history mismatch')
    start = time.perf_counter()
    bundle = prepare(data.load(),device)
    assert len(bundle[0]) == 3240
    print('prepared',len(bundle[0]),time.perf_counter()-start,flush=True)
    models = {}
    for s in fit.old.SEEDS:
        original = old['models'][str(s)]['final']
        base = fit.checkpoint('more',s,device,original)
        encoded = encode(base,bundle[0])
        print('features',s,time.perf_counter()-start,flush=True)
        for mode in MODES:
            models[f'{mode}_{s}'] = dict(fit_one(s,mode,encoded,bundle),base=original)
        assert models[f'point_{s}']['initial'] == models[f'pair_{s}']['initial']
        assert fit.old.parameters(base)==original
        del encoded,base
    assert keys == dependencies()
    summary = dict(models=models,inputs=keys,torch=str(torch.__version__),device=device,
                   seconds=time.perf_counter()-start,rows=len(bundle[0]),
                   peak=torch.cuda.max_memory_allocated() if device=='cuda' else None)
    if OUT.exists():
        saved = json.loads(OUT.read_bytes())
        assert saved['inputs'] == keys
        for name,m in models.items():
            assert saved['models'][name]['final'] == m['final']
    else:
        with OUT.open('x') as f:
            json.dump(summary,f,indent=1,allow_nan=False)
    print(summary['seconds'],summary['peak'])


if __name__=='__main__':
    main()
