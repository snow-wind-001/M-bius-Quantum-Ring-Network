"""Exploratory teaching policy. Inspect unobserved input counts before stopping."""
from __future__ import annotations

import numpy as np

from mqr.studies.compose_student import sign
from mqr.studies.harbor_rule import FIRST, SECOND, TRI, features, parts
from mqr.studies.harbor_turn import Adaptive
from mqr.studies.relay_student import Query


def counts(bits: np.ndarray, code: int) -> np.ndarray:
    col, _, _ = parts(code)
    return (bits.reshape(len(bits),20)[:,TRI[col]]>0).sum(1)


def fill(bits: np.ndarray, code: int, missing: np.ndarray, proposed: np.ndarray) -> np.ndarray:
    """Prioritize distinct missing bins, then reuse both, one or neither proposed index."""
    k = counts(bits,code)
    hit = missing[k]
    coverage = hit[FIRST].astype(int)+(hit[SECOND] & (k[FIRST]!=k[SECOND]))
    entropy = np.isin(np.arange(32),proposed)
    i = int((3*coverage+entropy[FIRST]+entropy[SECOND]).argmax())
    return np.array([FIRST[i],SECOND[i]])


class Coverage(Adaptive):
    """Check every paid row against the latest candidate before the stop decision."""

    def __init__(self, parent, policy: str):
        if policy not in ('base','reset','wait','cover'):
            raise ValueError('Unknown coverage strategy')
        super().__init__(parent,'early_reset' if policy=='reset' else 'early','turned')
        self.policy = policy
        self.start = 0
        self.purchases = []
        self.missing = self.staged_bits = None
        self.interventions = self.blocked = 0

    @classmethod
    def extend(cls, student: Adaptive, policy: str = 'cover') -> Coverage:
        """Keep every settled declaration and enable a coverage policy at a lesson boundary."""
        if (type(student) is not Adaptive or student.current is not None
                or student.pending is not None or student.context.mode != 'early'
                or policy not in ('wait','cover')):
            raise ValueError('Need a settled early learner without an active coverage policy')
        out = cls(student.parent,policy)
        vars(out).update(vars(student.fork()))
        out.start = len(student.ledger)
        return out

    def fork(self) -> Coverage:
        child = super().fork()
        child.purchases = []
        return child

    def offer(self, bits: np.ndarray, body: str, query: Query,
              lottery: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
        scores, ids = super().offer(bits,body,query,lottery)
        t = self.trial
        if t.window < 8 and len(ids):
            if self.missing is not None and self.policy=='cover':
                change = fill(bits,t.code,self.missing,ids)
                self.interventions += int(not np.array_equal(ids,change))
                # Replace the tentative pair before returning any commitments to the environment.
                ids = change
                t.pending = features(bits[ids], t.columns)
                self.pending = sign(scores[ids]),query.bias
            self.staged_bits = bits[ids].copy()
        return scores,ids

    def feedback(self, verdicts: list[bool]) -> dict:
        item = super().feedback(verdicts)
        self.missing = None
        if self.staged_bits is not None:
            self.purchases.append(self.staged_bits)
            self.staged_bits = None
        if item['window']<8 and self.trial.stop and self.policy in ('wait','cover'):
            count = counts(np.vstack(self.purchases), self.trial.code)
            absent = np.bincount(count,minlength=4)==0
            if absent.any():
                self.missing = absent
                self.trial.stop = False
                self.blocked += 1
        if item['window']>=8:
            self.purchases.clear()
        return item
