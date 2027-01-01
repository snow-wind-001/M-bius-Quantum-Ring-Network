"""E9 supplement. Spend a small audit before relying on a cross-cell update."""
from __future__ import annotations

import numpy as np

from mqr.studies.compose_student import sign
from mqr.studies.factor_student import Book
from mqr.studies.relay_student import Query
from mqr.studies.weave_student import Memory, Lesson, geometry, solve, choose, discretize, RIDGE

POLICIES = ('cover', 'reuse', 'discard', 'banks')


class Library(Memory):
    """At most three learned preconditioners. Never changes the stored behavior map."""

    def __init__(self, book: Book, policy: str, seed: int):
        if policy not in POLICIES:
            raise ValueError('Invalid transfer policy')
        super().__init__(book, 'active_plain' if policy == 'cover' else 'active', seed)
        self.policy = policy
        self.banks = [(self.same, self.different)]
        self.last_used = [-1]
        self.current = 0

    def switch(self, index: int) -> None:
        self.current = index
        self.same, self.different = self.banks[index]

    def fresh(self) -> str:
        if self.policy == 'discard':
            self.same.fill(0)
            self.different.fill(0)
            return 'discard'
        pair = np.zeros_like(self.same), np.zeros_like(self.same)
        if len(self.banks) == 3:
            index = int(np.argmin(self.last_used))
            self.banks[index] = pair
            self.switch(index)
            return 'replace'
        self.banks.append(pair)
        self.last_used.append(-1)
        self.switch(len(self.banks)-1)
        return 'add'

    def cost(self) -> dict:
        out = super().cost()
        out.update(banks=len(self.banks), evidence_bytes=len(self.banks)*out['evidence_bytes'])
        return out


def completion(cells: np.ndarray, order: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """At most eight observations, stopping once every visible cell has low uncertainty."""
    mask = np.zeros(16, dtype=bool)
    for _ in range(8):
        values = cov.diagonal()[cells[order]]
        if values.max() < .35:
            break
        row = order[np.argmax(values)]
        i = cells[row]
        mask[row] = True
        cov = cov-np.outer(cov[:,i], cov[:,i])/(RIDGE+cov[i,i])
    return mask


class SwitchLesson(Lesson):
    """Probe actual consequences before selecting a bank for the next update."""

    def __init__(self, memory: Library):
        super().__init__(memory)
        self.origin = memory.current
        self.event = 'reuse'
        self.probes = []
        self.trace = []
        self.alarm = False

    def action(self, cells: np.ndarray, query: Query) -> tuple[np.ndarray, np.ndarray]:
        i = len(self.rows)
        scores, mask = super().action(cells, query)
        if i not in (3,4):
            return scores, mask
        student = self.student
        order = np.random.default_rng([student.seed, len(student.receipts), 933, i]).permutation(16)
        if i == 3:
            cov = np.diag(RIDGE/(RIDGE+self.counts))
            mask = choose(cells, cov, order, False)
            for s,d in student.banks:
                m, edges = geometry(s, d, student.mode, student.perm)
                value = solve(m, self.counts, self.votes)[0]
                actions = sign(discretize(value)[cells[mask]]+query.bias)
                self.probes.append((actions, edges))
            if not np.array_equal(self.probes[self.origin][0], sign(scores[mask])):
                raise ArithmeticError('Bank trial did not match the serving action')
        else:
            mask = completion(cells, order, self.cov)
        ids, q, _, a = self.pending
        self.pending = ids, q, mask.copy(), a
        return scores, mask

    def feedback(self, correct: list[bool]) -> dict:
        was = self.value.copy()
        student = self.student
        if self.pending is None:
            raise RuntimeError('Missing action')
        _, _, mask, _ = self.pending
        row = super().feedback(correct)
        if len(self.rows) == 4:
            for actions, edges in self.probes:
                hits = int(np.sum(actions == np.array(row['y'])[mask]))
                flags = int(np.triu((edges>=.8) & (np.outer(self.votes, self.votes)<0), 1).sum())
                self.trace.append(dict(actions=actions.tolist(), hits=hits, clashes=flags))
            current = self.trace[self.origin]
            self.alarm = current['hits'] < 4 or current['clashes'] > 0
            ready = [i for i,r in enumerate(self.trace) if i != self.origin and r['clashes']==0
                     and r['hits'] >= 3 and r['hits'] > current['hits']]
            if ready:
                winner = max(ready, key=lambda i:self.trace[i]['hits'])
                student.switch(winner)
                self.event = 'wake'
            elif current['clashes'] >= 2 and student.policy in ('discard', 'banks'):
                self.event = student.fresh()
            if self.alarm:
                self.m = np.eye(16)
                self.value, self.cov = solve(self.m, self.counts, self.votes)
                row['step'] = float(np.linalg.norm(self.value-was))
                self.rows[-1]['step'] = row['step']
        if self.result:
            student.last_used[student.current] = len(student.receipts)
            self.result.update(operation=self.event, alarm=self.alarm, origin=self.origin,
                               destination=student.current, probes=self.trace, banks=len(student.banks))
        return row
