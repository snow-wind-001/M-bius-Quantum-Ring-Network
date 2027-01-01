"""Exact, guarded retirement of completed E37 continuous field blocks and local checkpoints."""
from __future__ import annotations

from dataclasses import dataclass
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import tempfile
import zlib

import numpy as np

from mqr.studies.berth_student import Archive, D, Field

CAP = 6
BLOCK_BYTES = CAP * 4 * D * 8
MIN_SAVING = 4096
LIMIT = 16 * 1024 * 1024
LESSONS = 4096
CARDS = 12
PAGE = b'EP1'
MAGIC = b'ESTUARY38/field/1\x00'
LOWER = np.tril_indices(D, -1)
MODES = ('keep', 'reset', 'fresh')


def check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _integer(value: int, maximum: int) -> bool:
    return type(value) is int and 0 <= value <= maximum


def _key(key: tuple) -> bool:
    return type(key) is tuple and len(key) == 2 and all(
        type(k) is str and 0 < len(k) <= 256 for k in key)


def _raw(x: np.ndarray) -> bytes:
    check(x.dtype == np.float64 and np.isfinite(x).all(), 'Invalid float64 state')
    return x.astype('<f8', copy=False).tobytes()


def _array(raw: bytes, shape: tuple) -> np.ndarray:
    check(len(raw) == math.prod(shape)*8, 'Wrong field size')
    value = np.frombuffer(raw, '<f8').reshape(shape).astype(float, copy=True)
    check(np.isfinite(value).all(), 'Nonfinite state')
    return value


def _shuffle(raw: bytes, reverse: bool = False) -> bytes:
    shape = (8, -1) if reverse else (-1, 8)
    return np.frombuffer(raw, np.uint8).reshape(shape).T.tobytes()


def _inflate(data: bytes, n: int) -> bytes:
    obj = zlib.decompressobj()
    try:
        raw = obj.decompress(data, n+1)
    except zlib.error as exc:
        raise ValueError('Damaged compressed field') from exc
    check(len(raw) == n and obj.eof and not obj.unused_data, 'Invalid compressed length')
    return raw


def _packet(value: bytes) -> bytes:
    return sha256(value).digest() + value


def fingerprint(blob: bytes) -> bytes:
    """Checksum for accidental corruption and stale revisions, not authentication."""
    check(len(blob) >= 32 and blob[:32] == sha256(blob[32:]).digest(), 'Damaged state')
    return blob[:32]


@dataclass(frozen=True)
class Dormant:
    """One full immutable block. A row stores exactly one [106] field and 0..3 normals."""
    data: bytes

    @property
    def nbytes(self) -> int:
        return len(self.data)

    def wake(self) -> list[np.ndarray]:
        fingerprint(self.data)
        check(self.data[32:35] == PAGE and len(self.data) >= 42, 'Wrong page version')
        codec = self.data[35]
        counts = self.data[36:42]
        check(codec <= 2 and max(counts) <= 3, 'Wrong page header')
        rows = sum(counts)+CAP
        raw = self.data[42:]
        if codec:
            raw = _inflate(raw, rows*D*8)
            if codec == 2:
                raw = _shuffle(raw, True)
        values = _array(raw, (rows, D))
        result = []
        i = 0
        for count in counts:
            result.append(values[i:i+1+count])
            i += 1+count
        return result


def _candidate(rows: list[np.ndarray]) -> tuple[Dormant, list[int]]:
    counts = bytes(len(x)-1 for x in rows)
    raw = b''.join(map(_raw, rows))
    options = [raw, zlib.compress(raw), zlib.compress(_shuffle(raw))]
    smallest = min(range(3), key=lambda i:len(options[i]))
    page = Dormant(_packet(PAGE+bytes([smallest])+counts+options[smallest]))
    return page, [42+len(data) for data in options]


class GuardedArchive(Archive):
    """Original six-write ring until a physically smaller, identical public readout is available."""

    def __init__(self, minimum: int = MIN_SAVING):
        check(_integer(minimum, BLOCK_BYTES), 'Invalid minimum saving')
        super().__init__()
        self.minimum = minimum
        self.last = None

    def read(self, key: tuple) -> tuple[np.ndarray, np.ndarray]:
        i, j, count = self.keys[key]
        block = self.blocks[i]
        if not isinstance(block, Dormant):
            return super().read(key)
        x = block.wake()[j]
        check(len(x) == count+1, 'Wrong archived normals')
        return x[0].copy(), x[1:].copy()

    def constraints(self) -> np.ndarray:
        """Wake a page once when collecting all protected normals, retaining their original order."""
        if not self.keys:
            return np.empty((0,D))
        rows = []
        for key, (i, j, n) in self.keys.items():
            block = self.blocks[i]
            if isinstance(block, Dormant):
                if j == 0:
                    page = block.wake()
                check(len(page[j]) == n+1, 'Constraint count mismatch')
                rows.append(page[j][1:])
            else:
                rows.append(super().read(key)[1])
        return np.concatenate(rows)

    def add(self, key: tuple, w: np.ndarray, rows: np.ndarray) -> None:
        check(_key(key) and len(self.keys) < LESSONS, 'Invalid key or lesson limit')
        super().add(key, w, rows)
        self.last = None
        if len(self.keys) % CAP:
            return
        # Do not mutate the dense source until the entire shadow passes.
        dense = super().read
        values = [np.vstack(dense(k)) for k in list(self.keys)[-CAP:]]
        self.last = dict(reason='invalid', source=BLOCK_BYTES, rows=sum(len(x) for x in values))
        try:
            shadow, sizes = _candidate(values)
            recovered = shadow.wake()
        except (ValueError, ArithmeticError, zlib.error):
            return
        match = all(x.shape == y.shape and _raw(x) == _raw(y)
                    for x,y in zip(values,recovered,strict=True))
        gain = BLOCK_BYTES-shadow.nbytes
        reason = 'mismatch' if not match else (
            'insufficient' if gain <= 0 or gain < self.minimum else 'retired')
        self.last.update(reason=reason, candidate_lengths=sizes, saving=gain, codec=shadow.data[35])
        if reason == 'retired':
            self.blocks[-1] = shadow


class StoredField(Field):
    """Persistable E37 learner. Start only when all existing constraints remain enforceable."""

    def __init__(self, mode: str = 'keep', seed: int = 0, minimum: int = MIN_SAVING):
        check(mode in MODES and _integer(seed, 2**63-1), 'Invalid student')
        super().__init__(mode, seed)
        self.archive = GuardedArchive(minimum)

    def begin(self, key: tuple) -> None:
        check(_key(key) and len(self.archive.keys) < LESSONS, 'Invalid lesson')
        count = sum(n for _,_,n in self.archive.keys.values())
        check(count <= D-3, 'Capacity exhausted. Retain existing constraints.')
        super().begin(key)

    def learn(self, x: np.ndarray, ranks: list) -> tuple:
        check(self.current is not None and len(self.cards) < CARDS, 'No open lesson or card limit')
        check(x.dtype == np.float64, 'Require float64 observations')
        return super().learn(x, ranks)


def _precision(h: np.ndarray) -> bytes:
    """Preserve the full [106,106] precision, including floating asymmetry at low bits."""
    check(h.shape == (D,D), 'Bad precision')
    raw = _raw(h)
    words = np.frombuffer(raw, '<u8').copy().reshape(D,D)
    words[LOWER] ^= words.T[LOWER]
    packed = zlib.compress(_shuffle(words.tobytes()))
    return b'X'+packed if len(packed) < len(raw) else b'R'+raw


def _expand(data: bytes) -> np.ndarray:
    check(data[:1] in (b'X',b'R'), 'Bad precision codec')
    if data[:1] == b'X':
        words = np.frombuffer(_shuffle(_inflate(data[1:],D*D*8),True), '<u8').copy().reshape(D,D)
        words[LOWER] ^= words.T[LOWER]
        data = words.tobytes()
    else:
        data = data[1:]
    h = _array(data,(D,D))
    check(np.allclose(h,h.T,atol=1.e-10,rtol=1.e-10), 'Asymmetric precision')
    try:
        np.linalg.cholesky(h)
    except np.linalg.LinAlgError as exc:
        raise ValueError('Invalid precision') from exc
    return h


def dumps(model: StoredField, note: dict | None = None) -> bytes:
    """Serialize a sealed learner or a paid prefix, with optional JSON classroom metadata."""
    archive = model.archive
    meta = dict(mode=model.mode, seed=model.seed, minimum=archive.minimum,
                keys=[(k,n) for k,(_,_,n) in archive.keys.items()],
                peak=model.peak, drift=model.drift, updates=model.updates,
                current=model.current, note={} if note is None else note)
    h = _precision(model.h)
    parts = [_raw(model.w),h]
    meta['precision'] = len(h)
    meta['blocks'] = []
    for p in archive.blocks:
        shape = p.nbytes if isinstance(p,Dormant) else 0
        meta['blocks'].append(shape)
        parts.append(p.data if shape else _raw(p))
    if model.current is not None:
        base = _precision(model.base)
        meta.update(base=len(base), cards=len(model.cards))
        parts.extend([_raw(model.center),base])
        for x,r in model.cards:
            parts.extend([_raw(x),r.tobytes()])
    header = json.dumps(meta, allow_nan=False, ensure_ascii=False, separators=(',',':')).encode()
    blob = _packet(b''.join([MAGIC,len(header).to_bytes(4,'little'),header,*parts]))
    check(len(blob) <= LIMIT, 'Checkpoint too large')
    return blob


def loads(blob: bytes) -> tuple[StoredField, dict]:
    """Read this format's trusted local checkpoint without executable serialization."""
    check(len(blob) <= LIMIT, 'Checkpoint too large')
    fingerprint(blob)
    pos = 32

    def take(n: int) -> bytes:
        nonlocal pos
        check(_integer(n,len(blob)-pos), 'Truncated checkpoint')
        pos += n
        return blob[pos-n:pos]

    check(take(len(MAGIC)) == MAGIC, 'Wrong field version')
    m = json.loads(take(int.from_bytes(take(4),'little')))
    model = StoredField(m['mode'],m['seed'],m['minimum'])
    archive = model.archive
    w = _array(take(D*8),(D,))
    h = _expand(take(m['precision']))
    count = len(m['keys'])
    check(count <= LESSONS and len(m['blocks']) == (count+CAP-1)//CAP, 'Inconsistent block count')
    for i,(words,n) in enumerate(m['keys']):
        k = tuple(words)
        check(_key(k) and k not in archive.keys and _integer(n,3), 'Wrong key or constraint count')
        archive.keys[k] = (*divmod(i,CAP),n)
    for i, size in enumerate(m['blocks']):
        check(_integer(size,BLOCK_BYTES), 'Wrong block size')
        if size:
            check(size < BLOCK_BYTES and BLOCK_BYTES-size >= archive.minimum
                  and CAP*(i+1)<=count, 'Invalid retired page')
            page = Dormant(take(size))
            check([len(x)-1 for x in page.wake()] == [n for _,n in m['keys'][CAP*i:CAP*(i+1)]],
                  'Incorrect page layout')
            archive.blocks.append(page)
        else:
            archive.blocks.append(_array(take(BLOCK_BYTES),(CAP,4*D)))
    rows = sum(n for _,_,n in archive.keys.values())
    check(rows <= D and (model.mode != 'fresh' or rows == 0), 'Out of protection capacity')
    if m['current'] is not None:
        model.begin(tuple(m['current']))
        model.center = _array(take(D*8),(D,))
        model.base = _expand(take(m['base']))
        check(_integer(m['cards'],CARDS), 'Too many cards')
        for _ in range(m['cards']):
            x = _array(take(16*D*8),(16,D))
            ranks = np.frombuffer(take(16), np.uint8).copy()
            check(ranks.max() < 16 and np.array_equal(np.unique(ranks),np.arange(int(ranks.max())+1)),
                  'Bad rank card')
            model.cards.append((x,ranks))
    check(pos == len(blob) and type(m['note']) is dict, 'Bad metadata or trailing bytes')
    check(_integer(m['updates'],(count+int(model.current is not None))*CARDS)
          and _integer(m['peak'],2**63-1) and 0 <= m['drift'] < 1.e-9, 'Bad counters')
    model.w, model.h = w,h
    model.peak, model.drift, model.updates = m['peak'],m['drift'],m['updates']
    return model,m['note']


def read(path: Path) -> bytes:
    """Read a single regular local state file, with a size limit."""
    check(not path.is_symlink() and path.is_file(), 'Require a regular state file')
    with path.open('rb') as f:
        # Reading LIMIT+1 directly can allocate 16 MiB for a 70 kB checkpoint.
        n = os.fstat(f.fileno()).st_size
        check(32 <= n <= LIMIT, 'Wrong checkpoint length')
        data = f.read(n+1)
    check(len(data) == n, 'Changed checkpoint length')
    fingerprint(data)
    return data


def commit(path: Path, data: bytes, previous: bytes | None = None) -> None:
    """Create or atomically replace after verifying the previous digest, on local POSIX filesystems."""
    loads(data)
    directory = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
    temp = None
    try:
        # All cooperating writers lock the directory, so rename cannot move the lock.
        fcntl.flock(directory,fcntl.LOCK_EX)
        if previous is None:
            check(not os.path.lexists(path), 'Target already exists')
        else:
            check(read(path)[:32] == previous, 'Stale revision')
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.estuary38_store_',delete=False) as f:
            temp = Path(f.name)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if previous is None:
            os.link(temp,path)
            temp.unlink()
        else:
            os.replace(temp,path)
        temp = None
        os.fsync(directory)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
        os.close(directory)
