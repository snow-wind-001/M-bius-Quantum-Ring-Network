"""Portable E9 boundaries. Rebuild the metric and protected map from paid receipts."""
from __future__ import annotations

import base64
import hashlib
import json
import math

import numpy as np

from mqr.studies import factor_checkpoint, weave_named
from mqr.studies.relay_student import Query
from mqr.studies.weave_student import Memory, MODES

MAGIC = b'E9-weave-v1\n'
FIELDS = {'mode','seed','capacity','paid','version','book','keys','receipts','weights'}
ROWS = {'action','paid','hits','errors','drift','step','reset','witness','table'}


def require(value: bool) -> None:
    if not value:
        raise ValueError('Invalid E9 boundary or inconsistent receipt')


def _bytes(data: bytes) -> str:
    return base64.b64encode(data).decode('ascii')


def _decode(src: str) -> bytes:
    return base64.b64decode(src, validate=True)


def load(payload: bytes, version: str) -> Memory:
    """Load only the six-window student. The checksum protects against accidental damage."""
    if isinstance(payload, bytes) and payload.startswith(weave_named.MARK):
        return weave_named.restore(payload, version)
    require(isinstance(payload, bytes) and payload.startswith(MAGIC))
    n = len(MAGIC)
    body = payload[n+32:]
    require(payload[n:n+32] == hashlib.sha256(body).digest())
    obj = json.loads(body)
    require(isinstance(obj, dict) and set(obj) == FIELDS and obj['version'] == version)
    require(type(obj['capacity']) is int and 1 <= obj['capacity'] <= 128 and obj['mode'] in MODES)
    require(type(obj['paid']) is int and isinstance(obj['receipts'], list))
    book = factor_checkpoint.load(_decode(obj['book']), version)
    student = Memory(book, obj['mode'], obj['seed'], obj['capacity'])
    dim = student.w.shape[1]
    keys = np.frombuffer(_decode(obj['keys']), dtype='<f8').reshape(-1,dim)
    require(np.isfinite(keys).all() and (keys[:,0] == 1).all() and len(keys) <= 2*obj['capacity'])
    for item in obj['receipts']:
        require(isinstance(item,dict) and set(item) == ROWS)
        require(item['action'] in ('add','freeze') and type(item['reset']) is bool)
        require(not item['reset'] or obj['mode'] == 'watch')
        require(all(type(item[f]) is int for f in ('paid','hits','errors')))
        require(17 <= item['paid'] <= 32 and 0 <= item['hits'] <= 8
                and 0 <= item['errors'] <= item['paid']-8)
        if obj['mode'] not in ('active','active_plain','watch'):
            require(item['paid'] == 32)
        for f in ('witness','table'):
            a = np.array(item[f])
            require(a.shape == (16,) and a.dtype.kind == 'i' and np.isin(a,(-1,0,1)).all())
        require(all(type(item[f]) in (int,float) and math.isfinite(item[f]) and item[f]>=0
                    for f in ('step','drift')))
        step = 0.
        if item['action'] == 'add':
            require(item['hits'] >= 7 and 8*item['errors'] <= item['paid']-8)
            i = len(student.c)
            require(i+2 <= len(keys))
            qs = tuple(Query(r[1:].astype(book.base.keys[0].dtype),0.,1.) for r in keys[i:i+2])
            op, step = student.register(qs, np.asarray(item['table']))
            require(op == 'add')
        require(math.isclose(step, item['step'], abs_tol=1e-8, rel_tol=1e-9)
                and item['drift'] <= 1e-8 and student.check() <= 1e-8)
        if item['reset']:
            student.same.fill(0)
            student.different.fill(0)
        product = np.outer(item['witness'], item['witness'])
        student.same += product > 0
        student.different += product < 0
        student.receipts.append(item)
        student.paid += item['paid']
    w = np.frombuffer(_decode(obj['weights']), dtype='<f8').reshape(student.w.shape)
    require(np.array_equal(keys, student.c) and student.paid == obj['paid']
            and np.isfinite(w).all() and np.max(np.abs(w-student.w)) <= 1e-8)
    student.w = w.copy()
    student.check()
    return student


def dump(memory: Memory, version: str) -> bytes:
    """Serialize a registered boundary. The caller must keep any open trial isolated."""
    if type(memory) is weave_named.Named:
        return weave_named.encode(memory, version)
    require(type(memory) is Memory)
    obj = dict(version=version, book=_bytes(factor_checkpoint.dump(memory.book, version)),
               mode=memory.mode, seed=memory.seed, capacity=memory.capacity, paid=memory.paid,
               receipts=memory.receipts, keys=_bytes(memory.c.astype('<f8').tobytes()),
               weights=_bytes(memory.w.astype('<f8').tobytes()))
    body = json.dumps(obj, allow_nan=False, separators=(',', ':')).encode()
    blob = MAGIC+hashlib.sha256(body).digest()+body
    other = load(blob, version)
    for k in ('c','w','y','same','different','perm'):
        require(np.array_equal(getattr(memory,k),getattr(other,k)))
    return blob
