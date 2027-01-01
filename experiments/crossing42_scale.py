"""E42A. Same 8,640 steps with four times as many independent openings or four copies."""
from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np
import torch

from experiments import crossing42_data as extra, crossing42_fit as fit
from mqr.studies.crossing42_shape import enrich

MODES = ('repeat','more')


def inputs(mode: str) -> dict:
    files = ('analysis/crossing42_scale_plan.md','experiments/crossing42_scale.py')
    result = {**fit.inputs('shape'), **{k:fit.old.digest(extra.env.ROOT/k) for k in files}}
    if mode == 'more':
        result.update(extra.lock())
        for start in extra.STARTS:
            path = extra.PATH/f'{start}.json'
            result[str(path.relative_to(extra.env.ROOT))] = fit.old.digest(path)
    return result


def prepare(mode: str, device: str) -> tuple:
    """Keep one copy of old data for repeat. Transfer new rows in small slices."""
    groups = [fit.old.data.load('train')]
    if mode == 'more':
        groups.append(extra.load())
    matrices = []
    for data in groups:
        print('prepare',len(data))
        for start in range(0,len(data),360):
            rows = data[start:start+360]
            x = np.stack([enrich(fit.old.tape.encode(row['history'])) for row in rows])
            raw = torch.tensor([r['ownership'] for r in rows])
            points = torch.tensor([r['points'] for r in rows])
            labels = fit.signs(raw,points,torch.tensor(fit.OPS.reshape(300,100)))
            matrices.append([t.to(device) for t in (torch.from_numpy(x),raw.float()/1.e6,points,labels)])
    arrays = tuple(torch.cat(block) for block in zip(*matrices,strict=True))
    assert len(arrays[0]) == (12960 if mode=='more' else 3240)
    return (*arrays,torch.tensor(fit.OPS.reshape(300,100),device=device,dtype=torch.float32)/12.)


def run(bundle: tuple, seed: int, mode: str, reference: dict) -> dict:
    x, target, pts, labels, ops = bundle
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if x.is_cuda:
        torch.cuda.reset_peak_memory_stats()
    net = fit.Comparison().to(x.device)
    initial = fit.old.parameters(net)
    assert initial==reference['initial']
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=60,eta_min=.0001)
    log = []
    start = perf_counter()
    for epoch in range(60):
        losses = []
        for part in np.split(rng.permutation(12960),144):
            ids = part%len(x)
            r = rng.integers(8,size=len(ids))
            sym = torch.as_tensor(fit.SYMMETRY[r],device=x.device)
            inv = torch.as_tensor(fit.INVERSE[r],device=x.device)
            a,b = fit.transform(x[ids],target[ids],sym)
            loc = inv.gather(-1,pts[ids])
            loss = fit.objective(net(a),b,loc,labels[ids],ops)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        scheduler.step()
        log.append(float(torch.stack(losses).mean().item()))
        if (epoch+1)%5==0:
            print(mode,seed,epoch+1,round(log[-1],6),round(perf_counter()-start,2))
    assert np.isfinite(log).all()
    final = fit.old.parameters(net)
    path = fit.CACHE/f'{mode}_{seed}.pt'
    if path.exists():
        fit.checkpoint(mode,seed,'cpu',final)
    else:
        torch.save(net.state_dict(),path)
    return dict(initial=initial,final=final,parameters=sum(p.numel() for p in net.parameters()),
                peak=torch.cuda.max_memory_allocated() if x.is_cuda else None,
                losses=log,seconds=perf_counter()-start)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=MODES)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    fit.CACHE.mkdir(parents=True,exist_ok=True)
    ref = json.loads(fit.old.OUT.read_bytes())
    assert ref['inputs']==fit.old.provenance()
    keys = inputs(args.mode)
    start = perf_counter()
    data = prepare(args.mode,args.device)
    elapsed = perf_counter()-start
    models = {str(seed):run(data,seed,args.mode,ref['models'][f'full_{seed}'])
              for seed in fit.old.SEEDS}
    assert inputs(args.mode)==keys
    path = fit.OUT/f'crossing42_fit_{args.mode}.json'
    if path.exists():
        previous = json.loads(path.read_bytes())
        assert previous['inputs']==keys
        for name,m in models.items():
            assert previous['models'][name]['final']==m['final']
    else:
        with path.open('x') as f:
            json.dump(dict(models=models,mode=args.mode,inputs=keys,device=args.device,
                           load_seconds=elapsed,torch=str(torch.__version__)),f,indent=1,allow_nan=False)


if __name__=='__main__':
    main()
