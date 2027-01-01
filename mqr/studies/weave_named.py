"""Named external lessons, independent of any fixed vocabulary. Replay at durable boundaries."""
from __future__ import annotations

import base64
import hashlib
import json

import numpy as np

from mqr.studies import factor_checkpoint
from mqr.studies.factor_student import Book
from mqr.studies.relay_language import lexemes
from mqr.studies.relay_student import Query
from mqr.studies.weave_switch import Library, SwitchLesson

MARK = b'E9-named-v1\n'


def owner(aliases: list[list[str]], text: str) -> int | None:
    """Require an unambiguous token shared across exactly one accepted wording pair."""
    if len(aliases) < 2:
        return None
    found = set()
    for token in set(lexemes(text)):
        match = [i for i, tokens in enumerate(aliases) if token in tokens]
        if len(match) == 1:
            found.add(match[0])
    return next(iter(found)) if len(found) == 1 else None


class Named(Library):
    """Use the bank policy. Unrecognized expressions fall back to the original E8 path."""

    def __init__(self, book: Book, seed: int, capacity: int = 32):
        if type(capacity) is not int or not 1 <= capacity <= 128:
            raise ValueError('Invalid binding limit')
        super().__init__(book, 'banks', seed)
        self.capacity = capacity
        self.aliases: list[list[str]] = []
        self.log: list[dict] = []

    def response(self, state: np.ndarray, q: Query, text: str) -> np.ndarray:
        if self.original(q):
            return self.book.score(state, q)
        if len(self.c) and np.any(np.linalg.norm(self.c[:, 1:]-q.cue, axis=1)<1e-6):
            return super().score(state, q)
        pos = owner(self.aliases, text)
        if pos is None:
            return self.book.score(state, q)
        residual = np.rint(self.w @ self.c[2*pos])
        return q.bias+residual[self.indices(state)]


def _pack(q: Query) -> list:
    return [base64.b64encode(q.cue.astype('<f8').tobytes()).decode('ascii'), q.bias, q.scale]


def _unpack(x: list, dtype: np.dtype) -> Query:
    b, bias, scale = x
    return Query(np.frombuffer(base64.b64decode(b, validate=True), '<f8').astype(dtype), bias, scale)


class NamedLesson(SwitchLesson):
    """Record only predicted coordinates, numerically encoded questions and paid verdicts."""

    def __init__(self, memory: Named):
        super().__init__(memory)
        self.steps: list[dict] = []
        self.common: list[str] = []

    def offer(self, ids: np.ndarray, q: Query, text: str) -> tuple[np.ndarray,np.ndarray]:
        scores, mask = self.action(ids, q)
        if not self.rows:
            self.common = sorted(set(lexemes(text)))
        elif len(self.rows) == 5:
            self.common = sorted(set(self.common).intersection(lexemes(text)))
        return scores, mask

    def feedback(self, correct: list[bool]) -> dict:
        if self.pending is None:
            raise RuntimeError('An action is required')
        ids, q, mask, acts = self.pending
        row = super().feedback(correct)
        self.steps.append(dict(ids=ids.tolist(), answers=acts.tolist(), rows=np.flatnonzero(mask).tolist(),
                               correct=correct.copy()))
        if self.result is not None:
            stored = self.common if self.result['action'] == 'add' else []
            if self.result['action'] == 'add':
                self.student.aliases.append(stored.copy())
            self.student.log.append(dict(t=_pack(self.first), p=_pack(q), common=stored.copy(),
                                         trace=self.steps, operation=self.event,
                                         release=self.result['action']))
        return row


def restore(blob: bytes, version: str) -> Named:
    """Replay every decision including the fourth-window shadow competition."""
    n = len(MARK)
    body = blob[n+32:]
    if not blob.startswith(MARK) or hashlib.sha256(body).digest() != blob[n:n+32]:
        raise ValueError('Damaged named student')
    obj = json.loads(body)
    book = factor_checkpoint.load(base64.b64decode(obj['source'], validate=True),version)
    memory = Named(book,obj['seed'],obj['capacity'])
    dtype = book.base.keys[0].dtype
    for row in obj['log']:
        trial = NamedLesson(memory)
        trial.common = row['common']
        if (not isinstance(trial.common, list) or trial.common != sorted(set(trial.common))
                or any(lexemes(word) != [word] for word in trial.common)):
            raise ValueError('Invalid token evidence')
        t,p = _unpack(row['t'],dtype), _unpack(row['p'],dtype)
        if len(row['trace'])!=6:
            raise ValueError('Incomplete transaction')
        for j, step in enumerate(row['trace']):
            trial.action(np.array(step['ids']),p if j==5 else t)
            trial.feedback(step['correct'])
        if memory.log[-1] != row:
            raise ValueError('Unable to reconstruct committed actions')
    if memory.paid != obj['paid'] or memory.check()>1e-8:
        raise ValueError('Ledger or protection mismatch')
    return memory


def encode(memory: Named, version: str) -> bytes:
    """No backbone duplication. Refit from the receipt ledger on load."""
    if len(memory.receipts)!=len(memory.log):
        raise ValueError('Unsettled history')
    obj = dict(seed=memory.seed, capacity=memory.capacity, paid=memory.paid, log=memory.log,
               source=base64.b64encode(factor_checkpoint.dump(memory.book,version)).decode('ascii'))
    body = json.dumps(obj, allow_nan=False, separators=(',',':')).encode()
    blob = MARK+hashlib.sha256(body).digest()+body
    replica = restore(blob,version)
    if (memory.current!=replica.current or memory.last_used!=replica.last_used
            or memory.aliases!=replica.aliases or not np.array_equal(memory.banks,replica.banks)
            or not np.array_equal(memory.c,replica.c) or not np.array_equal(memory.y,replica.y)
            or not np.allclose(memory.w,replica.w,atol=1e-8,rtol=0)):
        raise ValueError('Unexplained state at publication')
    return blob
