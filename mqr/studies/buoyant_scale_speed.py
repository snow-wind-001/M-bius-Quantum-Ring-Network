"""Optional exact fast path for E27; no cached inverse or lookup of unseen labels."""
from __future__ import annotations

import numpy as np

from mqr.studies.buoyant_scale import Catalog, Fact, PackedSelector, Soft
from mqr.studies.buoyant_scale_snapshot import restore
from mqr.studies.lagoon_agent import EYE, OFF
from mqr.studies.shoal_agent import Update


def schur(keys: np.ndarray, penalty: float) -> np.ndarray:
    """Keep the historical FP64 reduction order, avoiding an extra padded inverse."""
    inverse = np.empty((0,0))
    for i,row in enumerate(keys):
        cross = keys[:i]@row
        adj = inverse@cross
        n2 = float(row@row + penalty - cross@adj)
        if n2<penalty-1.e-8:
            raise ArithmeticError("Invalid private-coordinate length")
        v = np.empty(i+1)
        v[:-1] = -adj
        v[-1] = 1.
        correction = np.outer(v,v)
        correction /= n2
        correction[:i,:i] += inverse
        inverse = correction
    return inverse


class LeanFact(Fact):
    def prepare(self, x: np.ndarray, label: int) -> Update | None:
        i = self.find(x)
        if i is not None and label==self.labels[i]:
            return None
        if i is None:
            ident = self.pool.find(x)
            if ident is None:
                raise ValueError("Unknown semantic key")
            ids = np.append(self.ids,np.uint32(ident))
            labels = np.append(self.labels,np.uint8(label))
            keys = self.pool.rows(ids)
            previous = keys[:-1]
            inverse = schur(previous,self.penalty)
            similarity = previous@x
            adj = inverse@similarity
            n2 = float(x@x+self.penalty-similarity@adj)
            if n2<self.penalty-1.e-8:
                raise ArithmeticError("Invalid residual")
            delta = EYE[label]-similarity@self.dual
            alpha = np.vstack((self.dual,np.zeros(8)))+np.outer(np.append(-adj,1.),delta)/n2
            cost = np.linalg.norm(delta)/np.sqrt(n2)
        else:
            ids,labels = self.ids,self.labels.copy()
            keys = self.keys
            inverse = schur(keys,self.penalty)
            delta = EYE[label]-EYE[labels[i]]
            labels[i] = label
            alpha = self.dual+np.outer(inverse[:,i],delta)
            cost = np.linalg.norm(delta)*np.sqrt(inverse[i,i])
        del inverse
        gram = keys@keys.T
        gram.flat[::len(keys)+1] += self.penalty
        drift = float(abs(gram@alpha-EYE[labels]).max())
        if not drift<=1.e-8:
            raise ArithmeticError("Lost old behavior")
        return Update(ids,labels,alpha,np.empty((0,0)),float(cost),i is not None,drift)


class LeanHints(Soft):
    def teach(self, x: np.ndarray, prob: np.ndarray) -> None:
        i = self.basis.find(x)
        if i is None:
            ident = self.basis.pool.find(x)
            if ident is None:
                raise ValueError("Unknown key")
            self.basis.by_id[ident] = len(self.basis.ids)
            self.basis.ids = np.append(self.basis.ids,np.uint32(ident))
            self.targets = np.vstack((self.targets,prob))
        else:
            self.targets[i] = prob
        self.factors = schur(self.basis.keys,.5)@self.targets


class LeanSelector(PackedSelector):
    """Preserve full scores for priors and unseen inputs; accelerate exact inquiry."""
    def __init__(self, strategy: str = "learn", backend: str = "edit", *,
                 catalog: Catalog | None = None):
        super().__init__(strategy,backend,catalog=catalog)
        self.channels = [LeanFact(self.pool,self.solver) for _ in self.channels]
        self.hints = [LeanHints(self.pool,self.solver) for _ in self.hints]

    def infer(self, x: np.ndarray) -> np.ndarray:
        out = np.empty((len(x),3),dtype=np.int64)
        for i,row in enumerate(x):
            held = self.held.get(self.identity(row)) if self.held else None
            if held is not None:
                out[i] = list(held)
                continue
            for j,m in enumerate(self.channels):
                k = m.find(row[j])
                if k is None:
                    return super().infer(x)
                out[i,j] = int(m.labels[k])+OFF[j]
        return out

    @classmethod
    def resume(cls, blob: bytes, catalog: Catalog | None = None) -> LeanSelector:
        s = restore(blob,catalog)
        if s.solver!="replay":
            raise ValueError("Only replay snapshots have matching arithmetic")
        result = cls(s.strategy,s.backend,catalog=catalog)
        for a,b in zip(result.channels+result.hints,s.channels+s.hints,strict=True):
            vars(a).update(vars(b))
        vars(result).update({k:v for k,v in vars(s).items() if k not in ("channels","hints")})
        return result

