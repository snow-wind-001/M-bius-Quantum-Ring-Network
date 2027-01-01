"""Private E27 checkpoints, including unsettled actions. No external model objects or pickle."""
from __future__ import annotations

from array import array
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import os
import struct
import tempfile

import numpy as np

from mqr.studies.buoyant_scale import Catalog, DIM, PackedSelector

MAGIC = b"BYS1"
LIVE = {"active","pending","mass","settled","truth","path","predicted","q","evidence","n","t",
        "accepted","peak","cap","start","proposals","record","context","credit"}
DTYPES = {"<f8","<i8","<u4","|u1","|b1"}


def dump(s: PackedSelector) -> bytes:
    """Serialize current NumPy state and ring order, never the public catalogue itself."""
    body = bytearray()
    def attach(data):
        start = len(body)
        body.extend(data)
        return [start,len(data)]

    def encode(value):
        if isinstance(value,np.ndarray):
            if value.dtype.str not in DTYPES:
                raise ValueError("Unknown checkpoint precision")
            return {"array":attach(value.tobytes()),"shape":value.shape,"dtype":value.dtype.str}
        if isinstance(value,np.generic):
            return value.item()
        if isinstance(value,tuple):
            return {"items":[encode(v) for v in value]}
        if isinstance(value,list):
            return [encode(v) for v in value]
        if isinstance(value,dict):
            return {k:encode(v) for k,v in value.items()}
        return value

    controls = {k:v for k,v in vars(s).items() if k in LIVE}
    header = dict(catalog=s.pool.catalog.signature,strategy=s.strategy,solver=s.solver,
                  backend=s.backend,live=encode(controls),meter=dict(s.meter),
                  keys=attach(b"".join(s.pool.local)),filled=s.state.filled,
                  banks=[attach(v.tobytes()) for v in s.state.banks],
                  held=attach(b"".join(k+v for k,v in s.held.items())),
                  channels=encode([(c.ids,c.labels,c.dual,c.weights,c.credit,c.path,c.drift)
                                   for c in s.channels]),
                  hints=encode([(h.basis.ids,h.targets,h.factors) for h in s.hints]))
    meta = json.dumps(header,separators=(",",":"),allow_nan=False).encode()
    out = struct.pack("<Q",len(meta))+meta+body
    return MAGIC+sha256(out).digest()+out


def restore(blob: bytes, catalog: Catalog | None = None) -> PackedSelector:
    """Recover a snapshot from a trusted run. Detect accidental damage and key mismatch."""
    if len(blob)<44 or not blob.startswith(MAGIC) or sha256(blob[36:]).digest()!=blob[4:36]:
        raise ValueError("Damaged checkpoint")
    length = struct.unpack("<Q",blob[36:44])[0]
    if length>len(blob)-44:
        raise ValueError("Truncated metadata")
    data = memoryview(blob)[44+length:]
    meta = json.loads(blob[44:44+length])
    catalog = Catalog() if catalog is None else catalog
    if meta["catalog"]!=catalog.signature:
        raise ValueError("Different shared catalogue or ordering")
    s = PackedSelector(meta["strategy"],meta["backend"],solver=meta["solver"],catalog=catalog)

    def block(span):
        start,n = span
        if min(start,n)<0 or start+n>len(data):
            raise ValueError("Truncated record")
        return data[start:start+n]

    def decode(value):
        if isinstance(value,list):
            return [decode(v) for v in value]
        if isinstance(value,dict):
            if "items" in value:
                return tuple(decode(v) for v in value["items"])
            if "array" in value:
                tp = value["dtype"]
                shape = value["shape"]
                raw = block(value["array"])
                if (tp not in DTYPES or len(shape)>4 or any(d<0 for d in shape)
                        or np.dtype(tp).itemsize*math.prod(shape)!=len(raw)):
                    raise ValueError("Invalid array")
                return np.frombuffer(raw,dtype=tp).reshape(shape).copy()
            return {k:decode(v) for k,v in value.items()}
        return value

    raw = block(meta["keys"])
    if len(raw)%(DIM*8):
        raise ValueError("Partial key")
    for i,row in enumerate(np.frombuffer(raw,dtype="<f8").reshape(-1,DIM)):
        if s.pool.add(row)!=len(catalog.keys)+i:
            raise ValueError("Duplicate pool entry")
    total = len(catalog.keys)+len(s.pool.local)
    for c,row in zip(s.channels,decode(meta["channels"]),strict=True):
        c.ids,c.labels,c.dual,c.weights,c.credit,c.path,c.drift = row
        c.reindex()
        n = len(c.ids)
        if (len(c.by_id)!=n or np.any(c.ids>=total) or c.labels.shape!=(n,)
                or np.any(c.labels>7) or c.dual.shape!=((0 if s.solver=="dictionary" else n),8)):
            raise ValueError("Inconsistent response index")
    for h,row in zip(s.hints,decode(meta["hints"]),strict=True):
        h.basis.ids,h.targets,h.factors = row
        h.basis.reindex()
        n = len(h.basis.ids)
        if (len(h.basis.by_id)!=n or np.any(h.basis.ids>=total)
                or h.targets.shape!=(n,8) or h.factors.shape!=(n,8)):
            raise ValueError("Inconsistent hint index")
    held = block(meta["held"])
    if len(held)%15:
        raise ValueError("Invalid reserved keys")
    for j in range(0,len(held),15):
        key = bytes(held[j:j+12])
        if max(struct.unpack("<III",key))>=total:
            raise ValueError("Missing key for reservation")
        s.held[key] = bytes(held[j+12:j+15])
    banks = [array("b",bytes(block(span))) for span in meta["banks"]]
    if (list(map(len,banks))!=list(map(len,s.state.banks)) or not 0<=meta["filled"]<=32):
        raise ValueError("Incompatible ring state")
    s.state.banks = banks
    s.state.filled = meta["filled"]
    s.meter = Counter(meta["meter"])
    controls = decode(meta["live"])
    if not set(controls).issubset(LIVE):
        raise ValueError("Unknown field")
    for key,value in controls.items():
        setattr(s,key,value)
    return s


def save(s: PackedSelector, path: str | Path) -> None:
    """Atomically replace a local checkpoint after a successful file flush."""
    path = Path(path)
    payload = dump(s)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+".",delete=False) as f:
            tmp = Path(f.name)
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)



def fork(s: PackedSelector) -> PackedSelector:
    """In-process branch. Only immutable key bytes and the read-only catalogue are shared."""
    from copy import deepcopy
    return deepcopy(s,{id(s.pool.catalog):s.pool.catalog})
