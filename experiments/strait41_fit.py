"""E41. Fit both seed pairs without opening the blind panel. Checkpoints are local."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments import strait41_data as data
from mqr.studies import strait41_tape as tape
from mqr.studies.strait41_space import Spatial, SYMMETRY, adapt, cost, transform

SEEDS = (4101, 4102)
MODES = ('full', 'static')
CACHE = Path.home() / '.cache/mqr-strait41'
OUT = data.env.DATA / 'strait41_fit.json'


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def provenance() -> dict:
    files = ['experiments/strait41_fit.py', 'analysis/strait41_space_plan.md',
             'mqr/studies/strait41_space.py', 'mqr/studies/strait41_tape.py']
    root = data.env.ROOT
    paths = [data.TRAIN, *(data.PATH/f'{s}.json' for s in data.STARTS['train'])]
    return {**data.lock(), **{n: digest(root/n) for n in files},
            **{str(p.relative_to(root)): digest(p) for p in paths}}


def parameters(net: Spatial) -> str:
    state = sha256()
    for name, value in sorted(net.state_dict().items()):
        state.update(name.encode())
        state.update(value.detach().cpu().numpy().tobytes())
    return state.hexdigest()


def encode(rows: list, check_fifo: bool = False) -> tuple:
    """Read no teacher signal until the three visible snapshots have been encoded."""
    assert len(tape.NAMES) == 32 and tape.BASE == 16
    x = np.stack([tape.encode(r['history']) for r in rows])
    if check_fifo:
        for v, row in zip(x, rows, strict=True):
            np.testing.assert_array_equal(v, tape.encode(row['history'], direct=True))
    y = np.array([r['ownership'] for r in rows], np.float32) / 1.e6
    return torch.from_numpy(x), torch.from_numpy(y)


def load_model(name: str, expected: dict, device: str = 'cpu', path: Path = CACHE) -> Spatial:
    net = Spatial()
    net.load_state_dict(torch.load(path/f'{name}.pt', map_location='cpu', weights_only=True))
    if parameters(net) != expected[name]['final']:
        raise ValueError('wrong weights')
    return net.eval().to(device)


def fit(x: torch.Tensor, y: torch.Tensor, mode: str, seed: int, path: Path) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Spatial().to(x.device)
    initial = parameters(net)
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60, eta_min=.0001)
    x = adapt(x, mode)
    losses = []
    start = perf_counter()
    for epoch in range(60):
        values = []
        for idx in np.split(rng.permutation(len(x)), 36):
            ids = torch.as_tensor(SYMMETRY[rng.integers(8, size=len(idx))], device=x.device)
            a, b = transform(x[idx], y[idx], ids)
            loss = cost(net(a), b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            values.append(loss.detach())
        scheduler.step()
        losses.append(float(torch.stack(values).mean().item()))
        if (epoch+1) % 10 == 0:
            print(mode, seed, epoch+1, round(losses[-1], 6), round(perf_counter()-start, 2))
    assert np.isfinite(losses).all()
    final = parameters(net)
    if path.exists():
        load_model(path.stem, {path.stem: dict(final=final)}, path=path.parent)
    else:
        torch.save(net.state_dict(), path)
    peak = torch.cuda.max_memory_allocated() if x.is_cuda else None
    return dict(initial=initial, final=final, losses=losses, seconds=perf_counter()-start,
                parameters=sum(v.numel() for v in net.parameters()), peak=peak)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=('cuda','cpu'), default='cuda')
    parser.add_argument('--cache', type=Path, default=CACHE)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    args.cache.mkdir(parents=True, exist_ok=True)
    inputs = provenance()
    rows = data.load('train')
    assert len(rows) == 3240
    print('encoding', len(rows))
    x, y = [v.to(args.device) for v in encode(rows, check_fifo=True)]
    models = {}
    for seed in SEEDS:
        for mode in MODES:
            if x.is_cuda:
                torch.cuda.reset_peak_memory_stats()
            name = f'{mode}_{seed}'
            models[name] = fit(x, y, mode, seed, args.cache/f'{name}.pt')
        assert models[f'full_{seed}']['initial'] == models[f'static_{seed}']['initial']
    assert inputs == provenance()
    result = dict(inputs=inputs, models=models, positions=len(rows)*3,
                  torch=str(torch.__version__), device=args.device)
    if OUT.exists():
        prev = json.loads(OUT.read_bytes())
        assert prev['inputs'] == inputs
        for k in models:
            assert models[k]['final'] == prev['models'][k]['final']
    else:
        with OUT.open('x') as file:
            json.dump(result, file, indent=1, allow_nan=False)


if __name__ == '__main__':
    main()
