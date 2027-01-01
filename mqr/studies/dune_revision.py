"""Paid revocation of a confirmed E27 cue. No stage number or target is an input."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mqr.studies.buoyant_agent import MATCH, PROGRAMS, SIZES, Cue, Student, votes
from mqr.studies.buoyant_guard import Grounded

ARMS = ("revision", "guard", "freeze", "no_wake", "periodic", "jump", "local_edit", "direct")


@dataclass
class Trial:
    """A fixed edit nominated at one paid step; only future games can validate it."""
    origin: tuple
    game: int
    wins: int = 0
    cross: bool = False


class _Direct:
    """The plain control uses only the inherited exact domain and label dictionaries."""
    drift = path = 0.

    @staticmethod
    def prepare(x: np.ndarray, label: int) -> None:
        return None

    @staticmethod
    def commit(step: None) -> None:
        pass

    @staticmethod
    def size() -> int:
        return 0


def alternatives(code: int) -> tuple:
    p = PROGRAMS[code]
    return tuple((r, label, code + (label-p[r])*stride)
                 for r, stride in enumerate((8, 4, 1))
                 for label in range(SIZES[r]) if label != p[r])


EDITS = tuple(map(alternatives, range(48)))


class Revision(Grounded):
    """After E27 registration, buy four post-action bits per 16-action game.

    Each trial edits one cue in its typed role. The local comparator scopes edits
    to a whole request. No training sample, game history or teacher program is cached.
    """

    def __init__(self, mode: str = "revision"):
        if mode not in ARMS:
            raise ValueError(mode)
        super().__init__("guard")
        self.mode = mode
        if mode == "direct":
            self.ring.queue = True
            self.mem = [_Direct() for _ in SIZES]
        self.saved = {}
        self.local = {}
        self.trials: dict[tuple, Trial] = {}
        self.evidence = set()
        self.tracking = False
        self.last_edit = None
        self.peak_aux = 0
        self.peak_update = 0

    def _feasible(self, ids: tuple) -> int:
        if ids in self.local:
            return 1 << self.local[ids]
        if self.mode == "direct":
            return Student._feasible(self, ids)
        return super()._feasible(ids)

    def begin(self, query: tuple[Cue, ...]) -> None:
        super().begin(query)
        self.tracking = self.mode != "guard" and all(i in self.labels for i in self.current)
        if self.tracking:
            assert self.mask.bit_count() == 1

    def open(self) -> None:
        if not self.tracking:
            super().open()
            return
        if self.current is None or self.pending is not None:
            raise ValueError("No settled lesson")
        # Monitor even the deepest competing meaning. No reconstitution from replay.
        self.ring.resize(32)
        self.count["slots"] += 32
        self.count["games"] += 1
        self.count["monitored"] += 1
        self.step = self.purchases = self.ordinary = 0
        self.armed = True

    def offer(self, stones: list[int], pair: tuple[int, int]) -> tuple[int, bool]:
        if not self.tracking:
            return super().offer(stones, pair)
        if not self.armed or self.pending is not None or self.step >= 16:
            raise ValueError("No live decision")
        v = votes(stones, pair, self.ring)
        a = (v >> self.best) & 1
        history = ((v >> (self.best & ~3)) & 15) not in (0, 15)
        if self.mode == "periodic":
            pay = self.step % 4 == 0
        else:
            # Reserve two receipts for history-sensitive disagreements. If the
            # menu has too few, spend the remaining quota on the last decisions.
            pay = self.purchases < 4 and (
                history or self.ordinary < 2 or 16-self.step <= 4-self.purchases)
        self.ordinary += int(pay and not history)
        self.pending = (v, a, pay)
        self.count["actions"] += 1
        self.step += 1
        return a, pay

    def _key(self, role: int) -> tuple:
        return role, self.current if self.mode == "local_edit" else self.current[role]

    def _commit(self, role: int, label: int, code: int, trial: Trial) -> None:
        old = PROGRAMS[self.best][role]
        key = self._key(role)
        archived = self.saved.get(key) == label
        if self.mode == "local_edit":
            self.local[self.current] = code
        else:
            i = self.current[role]
            mem = self.mem[role]
            proposal = mem.prepare(self.cues[i].vector, label)
            if self.mode != "direct":
                if proposal is None or not proposal.edit or proposal.drift > 1.e-8:
                    raise ArithmeticError("Expected a protected registered edit")
                self.peak_update = max(self.peak_update, sum(t.nbytes for t in (
                    proposal.dual, proposal.keys, proposal.inverse, proposal.labels)))
            # A factor touching the withdrawn claim is no longer a certificate.
            keep = {ids: m for ids, m in self.edges.items() if i not in ids}
            mem.commit(proposal)
            self.labels[i], self.domain[i] = label, MATCH[role][label]
            self.edges = keep
        if self.mode != "no_wake":
            self.saved[key] = old
        self.count["wake" if archived else "write"] += 1
        self.last_edit = (self.count["games"], self.count["paid"], role, self.best, code,
                          int(archived), trial.game, trial.wins, int(trial.cross))
        self.mask = 1 << code
        self._predict()
        self.trials.clear()
        self.evidence.clear()

    def settle(self, feedback: bool | None) -> None:
        self.last_edit = None
        if self.pending is None:
            raise ValueError("No pending decision")
        v, a, pay = self.pending
        if (pay and type(feedback) is not bool) or (not pay and feedback is not None):
            raise ValueError("Exactly one bit iff purchased")
        if not self.tracking:
            super().settle(feedback)
            self.count["initial"] += int(pay)
            return
        self.pending = None
        if not pay:
            return
        self.count["paid"] += 1
        self.n += 1
        self.purchases += 1
        if self.mode == "freeze":
            self.count["watch"] += 1
            return
        g = self.count["games"]
        validating = False
        competing = []
        for r, label, code in EDITS[self.best]:
            if ((v >> code) & 1) == a:
                continue  # No information about this edit.
            scope = self._key(r)
            k = (scope, label)
            t = self.trials.get(k)
            if t is not None:
                if g <= t.game:
                    continue
                validating = True
                if feedback:
                    del self.trials[k]
                    self.count["veto"] += 1
                    continue
                t.wins += 1
                t.cross |= t.origin != self.current
                if t.wins >= 2 and (t.cross or self.mode == "local_edit"):
                    competing.append((t.wins, -r, -label, code, t))
            elif feedback:
                self.evidence.discard(k)
            elif k in self.evidence or self.saved.get(scope) == label:
                self.evidence.discard(k)
                t = self.trials[k] = Trial(self.current, g)
                self.count["nominations"] += 1
                if self.mode == "jump":
                    competing.append((0, -r, -label, code, t))
            else:
                self.evidence.add(k)
        self.count["validate" if validating else "watch"] += 1
        self.peak_aux = max(self.peak_aux, self.aux_bytes())
        if competing:
            _, r, label, code, trial = max(competing)
            self._commit(-r, -label, code, trial)

    def finish(self) -> None:
        if self.tracking:
            if self.pending is not None or self.current is None:
                raise ValueError("Unfinished purchase")
            self.armed, self.current, self.tracking = False, None, False
        else:
            super().finish()

    def aux_bytes(self) -> int:
        """Serialized logical bytes: uint32 IDs/games/wins, byte-sized fields."""
        key = 14 if self.mode == "local_edit" else 6
        return (len(self.saved)*key + len(self.local)*13 + len(self.evidence)*key
                + len(self.trials)*(key + 12 + 4 + 4 + 1))

    def payload(self) -> int:
        return super().payload()+self.aux_bytes()
