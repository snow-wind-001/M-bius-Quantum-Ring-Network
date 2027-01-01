"""E14 local inference and resumable weak supervision. Parent identifies the frozen E13 archive."""
from __future__ import annotations

import base64
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from secrets import token_hex
from tempfile import NamedTemporaryFile
from typing import Callable

import numpy as np

from mqr.studies.buoy_life import address
from mqr.studies.buoy_query import WIDTH, tokenize
from mqr.studies.buoy_role import analyze, Evidence, RoleReader
from mqr.studies.harbor_rule import rotation

MAGIC = b'E14-roles-v1\n'


def _store(x: np.ndarray) -> str:
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite weights')
    return base64.b64encode(x.astype('<f8',copy=False).tobytes()).decode('ascii')


def _read(text: str, shape: tuple) -> np.ndarray:
    raw = base64.b64decode(text,validate=True)
    x = np.frombuffer(raw,dtype='<f8').reshape(shape).astype(float,copy=True)
    if not np.isfinite(x).all():
        raise ValueError('Invalid weights')
    return x


def dump(r: RoleReader, root: str, clock: int) -> bytes:
    if (r.pending is not None or r.mode!='warm' or type(clock) is not int or clock<r.paid
            or r.paid!=sum(s.count for s in r.slots.values())):
        raise ValueError('Cannot publish unresolved state')
    rows = [dict(key=k,names=s.names,choice=s.choice,count=s.count,prior=_store(s.prior),
                votes=_store(s.votes),accum=_store(s.accum)) for k,s in r.slots.items()]
    doc = dict(root=root,paid=r.paid,clock=clock,signs=list(r.signs.items()),slots=rows,
               prototypes=[_store(x) for x in r.prototypes])
    body = json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    return MAGIC+sha256(body).digest()+body


def load(blob: bytes, root: str) -> tuple[RoleReader,int]:
    body = blob[len(MAGIC)+32:]
    if not blob.startswith(MAGIC) or sha256(body).digest()!=blob[len(MAGIC):len(MAGIC)+32]:
        raise ValueError('Damaged archive')
    doc = json.loads(body)
    if root!=doc['root']:
        raise ValueError('Wrong parent')
    r = RoleReader('warm')
    for row in doc['slots']:
        key, names = tuple(row['key']), tuple(tuple(t) for t in row['names'])
        count,choice = row['count'],row['choice']
        if (not key or key in r.slots or names!=tuple(sorted(set(names))) or len(names)!=4 or
                type(count) is not int or count<0 or choice is not None and
                (type(choice) is not int or not 0<=choice<4 or count<3)):
            raise ValueError('Broken context')
        n = 4 if choice is None or row['accum'] else 0
        r.slots[key] = Evidence(names,_read(row['prior'],(n,)),_read(row['votes'],(n,)),
                                 _read(row['accum'],(n,WIDTH)),count,choice)
    r.signs = {tuple(k):s for k,s in doc['signs']}
    r.prototypes = [_read(v,(WIDTH,)) for v in doc['prototypes']]
    r.paid = doc['paid']
    if (len(r.prototypes)!=sum(s.choice is not None for s in r.slots.values())
            or not all(v in (-1,1) for v in r.signs.values())
            or dump(r,root,doc['clock'])!=blob):
        raise ValueError('Inconsistent archive')
    return r,doc['clock']


def save(path: Path, blob: bytes, root: str) -> None:
    """Do not replace a publication or create an unresolved one."""
    load(blob,root)
    if path.suffix!='.e14' or path.is_symlink() or path.exists() or not path.parent.is_dir():
        raise ValueError('Choose a new .e14 filename')
    with NamedTemporaryFile(dir=path.parent,delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
            os.link(temp,path)
        finally:
            temp.unlink(missing_ok=True)


def compact(r: RoleReader, held: list) -> RoleReader:
    """Return a detached candidate only if every registered context survives blind rechecks."""
    if r.pending is not None:
        raise RuntimeError('Unsettled feedback')
    new = deepcopy(r)
    released = {k for k,s in new.slots.items() if s.choice is not None}
    verified = set()
    for key in released:
        s = new.slots[key]
        s.accum = np.empty((0,WIDTH))
        s.prior,s.votes = np.empty(0),np.empty(0)
    for before,after in held:
        if before.key not in released or after.key!=before.key or not np.array_equal(before.row,after.row):
            raise ValueError('Unmatched recheck')
        if not np.array_equal(r.scores(before),new.scores(after)):
            raise ArithmeticError('Changed score')
        verified.add(before.key)
    if not released or verified!=released:
        raise ValueError('Missing evidence')
    return new


class Session:
    """Read frozen E13 actions. No exam target or correct skill ID enters this object."""

    def __init__(self, reader: RoleReader, titles: list[str], codes: list[int], clock: int):
        if len(titles)!=len(codes) or not titles or reader.pending is not None:
            raise ValueError('Invalid source bank')
        self.reader,self.clock,self.codes = reader,clock,codes
        self.titles = [set(tokenize(t)) for t in titles]
        self.vocab = tuple(sorted(set.union(*self.titles)-set.intersection(*self.titles)))
        self.pending = None

    def describe(self, text: str, encode: Callable) -> tuple:
        terms = set(tokenize(text)).intersection(self.vocab)
        ids = np.array([j for j,t in enumerate(self.titles) if len(terms & t)==3],int)
        if len(terms)!=4 or not len(ids):
            raise ValueError('Need four known items and a published three-item subset')
        slot = self.reader.slots.get(address(text,self.vocab))
        off = slot is not None and slot.choice is not None and not slot.accum.size
        z = np.zeros((len(tokenize(text)),5,1024)) if off else encode(text)
        return analyze(text,z,self.vocab,self.titles,ids),ids,off

    def ask(self, text: str, bits: np.ndarray, teach: bool, encode: Callable, seed: int) -> dict:
        if (self.pending is not None or type(teach) is not bool or bits.ndim!=3 or
                bits.shape[1:]!=(5,4) or not 1<=len(bits)<=32 or (teach and len(bits)!=32)):
            raise ValueError('Invalid query or outstanding payment')
        item,ids,off = self.describe(text,encode)
        bank = np.stack([rotation(bits,self.codes[i]) for i in ids])
        prev = self.reader.slots.get(item.key)
        if prev and prev.choice is not None and prev.choice not in item.row:
            raise ValueError('Requested program absent from this library')
        req,receipt = [],None
        if teach:
            stage = deepcopy(self.reader)
            rng = np.random.default_rng([seed,19635,self.clock])
            pick,row,phase = stage.offer(item,bank,rng.permutation(32))
            if row is None:
                self.reader = stage
                self.clock += 1
            else:
                receipt,req = token_hex(16),[row]
                self.pending = receipt,stage
        else:
            phase = 'read'
            pick = int(self.reader.scores(item)[item.row].argmax())
        return dict(answer=np.where(bank[pick]>0,'A','B').tolist(),requested=req,commitment=receipt,
                    phase=phase,closed=off,candidates=len(ids))

    def settle(self, token: str, verdict: bool) -> str:
        if self.pending is None or token!=self.pending[0] or type(verdict) is not bool:
            raise ValueError('One unspent receipt and Boolean required')
        stage = self.pending[1]
        result = stage.settle(verdict)
        self.reader,self.pending = stage,None
        self.clock += 1
        return result

    def snapshot(self, root: str) -> bytes:
        if self.pending is not None:
            raise RuntimeError('Outstanding payment')
        return dump(self.reader,root,self.clock)

