"""Frozen, local student. The public input is the move prefix, never the examiner."""
from __future__ import annotations

import json

import numpy as np
import torch

from experiments import crossing42_fit as fit
from mqr.studies.strait41_alias import OPS
from mqr.studies.strait41_space import SYMMETRY, adapt


def candidates(maps: np.ndarray, axis: int, explicit: int, pts: list) -> np.ndarray:
    """[3,100] ownership -> [16,3] public utilities for all latent slot values."""
    if (axis not in (0,1) or explicit not in range(3) or len(pts)!=16 or len(set(pts))!=16
            or min(pts)<0 or max(pts)>99 or maps.shape!=(3,100) or not np.isfinite(maps).all()):
        raise ValueError('bad public menu')
    frames = maps.astype(np.float64)
    frames[1:] = frames[:1]-frames[1:]
    if axis==0:
        return OPS[explicit,pts] @ frames.T
    return (OPS[:,pts] @ frames[explicit]).T


class Predictor:
    """Each forecast averages the same two frozen fits and eight restored symmetries."""

    def __init__(self, mode: str='rank', device: str='cpu'):
        self.mode = mode
        self.device = device
        self.networks = []
        self.fingerprints = {}
        if mode in ('full','static'):
            report = json.loads(fit.old.OUT.read_bytes())['models']
            for seed in fit.old.SEEDS:
                key = f'{mode}_{seed}'
                self.networks.append(fit.old.load_model(key,report,device))
                self.fingerprints[str(seed)] = report[key]['final']
        else:
            if mode not in (*fit.MODES,'repeat','more'):
                raise ValueError('unrecognized model')
            report = json.loads((fit.OUT/f'crossing42_fit_{mode}.json').read_bytes())
            if report['mode']!=mode:
                raise ValueError('mismatched fit')
            for seed in fit.old.SEEDS:
                final = report['models'][str(seed)]['final']
                self.networks.append(fit.checkpoint(mode,seed,device,final))
                self.fingerprints[str(seed)] = final
        self.ids = torch.tensor(SYMMETRY.reshape(-1),device=device)
        self.inv = torch.tensor(fit.INVERSE,device=device)

    @torch.no_grad()
    def forecast(self, batch: torch.Tensor) -> tuple:
        """Input [B,3,32,10,10], per-seed single- and eight-view [2,B,3,100]."""
        x = adapt(batch,'static' if self.mode=='static' else 'full')
        x = x.reshape(len(x),3,32,100)[...,self.ids]
        x = x.reshape(len(x),3,32,8,10,10).permute(0,3,1,2,4,5).reshape(-1,3,32,10,10)
        restore = self.inv[None,:,None,:].expand(len(batch),8,3,100)
        out = []
        for model in self.networks:
            value = model(x).reshape(len(batch),8,3,100).gather(-1,restore)
            out.append(torch.stack((value[:,0],value.mean(1))))
        single,orbit = torch.stack(out,dim=1).cpu().numpy().astype(np.float64)
        return single,orbit

    def field(self, history: list, direct: bool=False) -> np.ndarray:
        x = fit.old.tape.encode(history,direct)
        if self.mode in ('shape','repeat','more'):
            from mqr.studies.crossing42_shape import enrich
            x = enrich(x)
        _,orbit = self.forecast(torch.tensor(x[None],device=self.device))
        return orbit[:,0].mean(0)

    def menu(self, history: list, axis: int, explicit: int, pts: list) -> np.ndarray:
        return candidates(self.field(history),axis,explicit,pts)
