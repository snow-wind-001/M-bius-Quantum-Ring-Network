"""Storage-compatible E26 selector: exact FP64 interning and ephemeral ridge solvers."""
from __future__ import annotations

from hashlib import sha256
import struct

import numpy as np

from mqr.studies.lagoon_agent import DIM, EYE
from mqr.studies.shoal_agent import Memory, Update
from mqr.studies.shoal_pilot import Hints
from mqr.studies.sounder_agent import Selector


def raw(x: np.ndarray) -> bytes:
    return np.asarray(x,dtype="<f8").tobytes()


class Catalog:
    """Immutable, unlabelled dictionary. No enrollment or search of unseen neighbors."""
    def __init__(self, rows=()):
        unique = {}
        for x in rows:
            if np.shape(x)!=(DIM,) or not np.isfinite(x).all():
                raise ValueError("Expected finite [1024] embeddings")
            unique.setdefault(raw(x),len(unique))
        self.keys = tuple(unique)
        self._index = unique
        h = sha256()
        for key in self.keys:
            h.update(key)
        self.signature = h.hexdigest()

    def size(self) -> int:
        return len(self.keys)*DIM*8


class Pool:
    """Shared and personal vectors, addressed by a 32-bit handle in insertion order."""
    def __init__(self, catalog: Catalog | None = None):
        self.catalog = catalog if catalog is not None else Catalog()
        self.local: list[bytes] = []
        self.index: dict[bytes,int] = {}

    def find(self, x: np.ndarray) -> int | None:
        q = raw(x)
        i = self.catalog._index.get(q)
        return self.index.get(q) if i is None else i

    def add(self, x: np.ndarray) -> int:
        i = self.find(x)
        if i is not None:
            return i
        i = len(self.catalog.keys)+len(self.local)
        if i>=2**32 or np.shape(x)!=(DIM,) or not np.isfinite(x).all():
            raise ValueError("Invalid or excessive key")
        key = raw(x)
        self.local.append(key)
        self.index[key] = i
        return i

    def get(self, i: int) -> bytes:
        n = len(self.catalog.keys)
        return self.catalog.keys[i] if i<n else self.local[i-n]

    def rows(self, indices: np.ndarray) -> np.ndarray:
        return np.frombuffer(b"".join(self.get(int(i)) for i in indices),dtype="<f8").reshape(-1,DIM)

    def size(self) -> int:
        return DIM*8*len(self.local)


def rebuild(x: np.ndarray, penalty: float) -> np.ndarray:
    """Reproduce E25's iterative Schur complements in the original FP64 order."""
    inv = np.empty((0,0))
    for i,row in enumerate(x):
        cross = x[:i] @ row
        adjusted = inv @ cross
        norm2 = float(row @ row + penalty - cross @ adjusted)
        if norm2<penalty-1.e-8:
            raise ArithmeticError("Invalid private-coordinate residual")
        v = np.append(-adjusted,1.)
        inv = np.pad(inv,(0,1)) + np.outer(v,v)/norm2
    return inv


def cg(x: np.ndarray, y: np.ndarray, penalty: float = .5) -> np.ndarray:
    """Batched conjugate gradients for [n,8] responses; no [n,n] persistent or work matrix."""
    result = np.zeros_like(y)
    r = y.copy()
    p = r.copy()
    rr = (r*r).sum(axis=0)
    for _ in range(2*len(y)+32):
        active = rr>1.e-24
        if not active.any():
            break
        ap = x @ (x.T @ p) + penalty*p
        target = (p*ap).sum(axis=0)
        if np.any(target[active]<=0):
            raise ArithmeticError("Invalid CG direction")
        alpha = np.divide(rr,target,out=np.zeros_like(rr),where=active)
        result += p*alpha
        r -= ap*alpha
        new = (r*r).sum(axis=0)
        p = r+p*np.divide(new,rr,out=np.zeros_like(new),where=active)
        rr = new
    residual = x@(x.T@result)+penalty*result-y
    if not np.isfinite(result).all() or np.max(np.abs(residual),initial=0.)>1.e-9:
        raise ArithmeticError("CG response check failed")
    return result


class Index:
    """Per-role enrollment is disjoint even when key bytes are shared."""
    def __init__(self, pool: Pool):
        self.pool = pool
        self.ids = np.empty(0,np.uint32)
        self.by_id = {}

    @property
    def keys(self) -> np.ndarray:
        return self.pool.rows(self.ids)

    def find(self, x: np.ndarray) -> int | None:
        i = self.by_id.get(self.pool.find(x))
        # Original enrollment uses numeric equality (+0 == -0), while held triples
        # distinguish their complete byte strings. Keep these invariants separate.
        if i is None and len(self.ids) and 0. in x:
            return next((j for j,y in enumerate(self.keys) if np.array_equal(x,y)),None)
        return i

    def reindex(self) -> None:
        self.by_id = {int(j):i for i,j in enumerate(self.ids)}


class Fact(Index):
    """One private coordinate per enrolled semantic key, with no saved inverse."""
    penalty = .5
    table = False
    reward = Memory.reward

    def __init__(self, pool: Pool, solver: str):
        super().__init__(pool)
        self.solver = solver
        self.labels = np.empty(0,np.uint8)
        self.dual = np.empty((0,8))
        self.weights = np.full(5,.2)
        self.credit = np.array([.5,.5])
        self.path = self.drift = 0.

    def size(self) -> int:
        return sum(a.nbytes for a in (self.ids,self.labels,self.dual,self.weights,self.credit))

    def prior(self, x: np.ndarray, peers: list) -> tuple:
        return Memory.prior(self,x,[] if self.solver=="dictionary" else peers)

    def scores(self, x: np.ndarray) -> np.ndarray:
        if self.solver!="dictionary":
            return Memory.scores(self,x)
        result = np.zeros((len(x),8))
        for j,q in enumerate(x):
            i = self.find(q)
            if i is not None:
                result[j,self.labels[i]] = 1.
        return result

    def prepare(self, x: np.ndarray, label: int) -> Update | None:
        i = self.find(x)
        if i is not None and self.labels[i]==label:
            return None
        ident = self.pool.find(x)
        if ident is None:
            raise ValueError("Register via begin before writing")
        ids = self.ids if i is not None else np.append(self.ids,np.uint32(ident))
        labels = self.labels.copy() if i is not None else np.append(self.labels,np.uint8(label))
        if i is not None:
            labels[i] = label
        if self.solver=="replay":
            original = Memory()
            original.keys = self.keys
            original.labels = self.labels
            original.dual = self.dual
            original.inverse = rebuild(original.keys,self.penalty)
            original.find = self.find
            step = original.prepare(x,label)
            dual,length,drift = step.dual,step.step,step.drift
        elif self.solver=="cg":
            keys = self.pool.rows(ids)
            y = EYE[labels]
            dual = cg(keys,y,self.penalty)
            drift = float(abs(keys@(keys.T@dual)+self.penalty*dual-y).max())
            delta = dual.copy()
            delta[:len(self.dual)] -= self.dual
            length = float(np.sqrt(np.sum((keys.T@delta)**2)+self.penalty*np.sum(delta**2)))
        else:
            dual,length,drift = self.dual,0.,0.
        return Update(ids,labels,dual,np.empty((0,0)),length,i is not None,drift)

    def commit(self, step: Update | None) -> None:
        if step is not None:
            self.ids,self.labels,self.dual = step.keys,step.labels,step.dual
            if not step.edit:
                self.by_id[int(self.ids[-1])] = len(self.ids)-1
            self.path += step.step
            self.drift = max(self.drift,step.drift)


class Soft:
    predict = Hints.predict

    def __init__(self, pool: Pool, solver: str):
        self.solver = solver
        self.basis = Index(pool)
        self.targets = np.empty((0,8))
        self.factors = np.empty((0,8))

    def teach(self, x: np.ndarray, prob: np.ndarray) -> None:
        i = self.basis.find(x)
        if i is None:
            ident = self.basis.pool.find(x)
            if ident is None:
                raise ValueError("Unknown teaching key")
            self.basis.by_id[ident] = len(self.basis.ids)
            self.basis.ids = np.append(self.basis.ids,np.uint32(ident))
            self.targets = np.vstack((self.targets,prob))
        else:
            self.targets[i] = prob
        keys = self.basis.keys
        self.factors = (rebuild(keys,.5)@self.targets if self.solver=="replay"
                        else cg(keys,self.targets))

    def size(self) -> int:
        return self.basis.ids.nbytes+self.targets.nbytes+self.factors.nbytes


class PackedSelector(Selector):
    """Drop-in Selector for strategy=learn. Optional shared catalog, no lookup of labels."""
    def __init__(self, strategy: str = "learn", backend: str = "edit", *,
                 solver: str = "replay", catalog: Catalog | None = None):
        if solver not in ("replay","cg","dictionary") or backend not in ("edit","queue"):
            raise ValueError("Unknown solver or recurrent backend")
        if solver=="dictionary":
            strategy = "off"
        super().__init__(strategy,backend)
        self.solver = solver
        self.backend = backend
        self.pool = Pool(catalog)
        self.channels = [Fact(self.pool,solver) for _ in self.channels]
        self.hints = [Soft(self.pool,solver) for _ in self.hints]

    def begin(self, x: np.ndarray, cap: int = 48) -> None:
        super().begin(x,cap)
        for q in self.active:
            self.pool.add(q)

    def identity(self, x: np.ndarray) -> bytes:
        ids = tuple(self.pool.find(row) for row in x)
        return b"" if None in ids else struct.pack("<III",*ids)

    def size(self) -> int:
        return super().size()+self.pool.size()

