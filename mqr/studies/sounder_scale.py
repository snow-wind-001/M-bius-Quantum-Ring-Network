"""Revision of an online Go-history program under paid, independent confirmation."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math

import numpy as np

from mqr.studies.lagoon_compact import Compact
from mqr.studies.shoal_scale import (DEPTH, Evidence, Offer, alternatives, answer, family,
                                     fingerprint, locations, program)
from mqr.studies.shore_go import State

ARMS = ("review","fixed","fifo","lookup","locked","global","forget","instant")
LOG_HIT = math.log(.65/.94)
LOG_MISS = math.log(.35/.06)
UNIFORM = np.full((5,8),.125)
UNIFORM.setflags(write=False)


def depth(code: int) -> int:
    return DEPTH[family(code)]


@dataclass
class Record:
    """Two persistent 16-bit routes and one transient race per cue, never teacher IDs."""
    route: int = -1
    prior: int = -1
    mode: str = "learn"
    race: Evidence | None = None
    alarm: float = 0.
    candidate: int = -1
    pause: int = 0


class Memory:
    """A two-bit family and three optional four-bit conditioned corrections."""
    def __init__(self, arm: str):
        self.arm = arm
        self.channels = [] if arm=="lookup" else [Compact() for _ in range(3)]
        self.patches = 0

    def read(self, route: int, x: np.ndarray) -> int:
        if route<0 or not self.channels:
            return route
        group = route&3
        indices = [-1]*3
        for i,c in enumerate(self.channels):
            if group==2 or i==group:
                label = (route>>(2+4*i))&15
                indices[i] = label-1 if label else int(c.scores(x[i:i+1]).argmax())
        return program(group,tuple(indices))

    def write(self, code: int, x: np.ndarray) -> int | None:
        """Never edit a locked row. Resolve contradictions with a local label if allowed."""
        if not self.channels:
            return code
        route = family(code)
        updates = []
        for i,y in enumerate(locations(code)):
            if y<0:
                continue
            m = self.channels[i]
            offer = m.propose(x[i],y)
            if offer is None:
                if self.arm=="global":
                    return None
                route |= (y+1)<<(2+4*i)
            elif offer.norm:
                updates.append((m,offer,y))
        for m,offer,y in updates:
            m.commit(offer,UNIFORM,y)
        self.patches += int(route>=4)
        if self.read(route,x)!=code:
            raise ArithmeticError("Failed to materialize the confirmed behavior")
        return route

    def size(self) -> int:
        return sum(m.size() for m in self.channels)


class Controller:
    """No question ID or cycle counter. One 3x1024 cue before the opening."""
    def __init__(self, arm: str = "review"):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.memory = Memory(arm)
        self.book: dict[bytes,Record] = {}
        self.cost = Counter()
        self.step = 16
        self.pending = None
        self.main = self.shadow = None
        self.last_depth = 8

    def stored_bytes(self) -> int:
        """Packed route array excluding mode and temporary learning states."""
        return self.memory.size()+len(self.book)*(16+(2 if self.arm=="forget" else 4))

    def _footprint(self) -> None:
        trial = sum(q.race.mass.nbytes+q.race.wins.nbytes for q in self.book.values()
                    if q.race is not None)
        n = self.main.width+(self.shadow.width if self.shadow else 0)
        self.cost["bank_peak"] = max(self.cost["bank_peak"],n)
        self.cost["trial_peak"] = max(self.cost["trial_peak"],trial)
        self.cost["packed_peak"] = max(self.cost["packed_peak"],trial+self.x.nbytes+n+
                                       self.stored_bytes())

    def begin(self, x: np.ndarray) -> None:
        if self.step!=16 or self.pending is not None:
            raise ValueError("Previous game not finished")
        self.tag = fingerprint(x)
        self.x = x.copy()
        r = self.book.setdefault(self.tag,Record())
        self.r = r
        self.current = self.memory.read(r.route,x)
        self.archive = self.memory.read(r.prior,x)
        self.stage = r.mode
        self.done = False
        self.step = self.moves = self.check_n = self.margin = 0
        self.check_e = 0.
        self.result = ""
        self.action_code = self.current
        self.main = self.shadow = None
        queue = self.arm in ("fifo","lookup")
        width = depth(self.current)
        if self.stage=="learn":
            if r.race is None:
                r.race = Evidence.create()
                if self.current>=0:
                    saved = self.archive>=0
                    r.race.mass *= .15 if saved else .85
                    r.race.mass[self.current] += .15
                    if saved:
                        r.race.mass[self.archive] += .70
            width = 32
        elif self.stage=="check":
            self.action_code = r.candidate
            width = depth(r.candidate)
            if self.current>=0 and self.arm!="fixed":
                self.shadow = State(depth(self.current),queue)
        elif self.stage=="sleep":
            r.pause -= 1
            if r.pause==0:
                r.mode = "learn"
        self.main = State(32 if self.arm=="fixed" else width,queue)
        self.cost["games"] += 1
        self.cost["reopen"] += int(self.main.width>self.last_depth)
        self.cost["shrink"] += int(self.main.width<self.last_depth)
        self.last_depth = self.main.width
        self._footprint()

    def observe(self, point: int) -> None:
        if self.moves>=64:
            raise ValueError("No more observations")
        self.moves += 1
        for i,bank in enumerate((self.main,self.shadow)):
            if bank is None:
                continue
            if bank.filled==32:
                bank.filled = 31
            bank.observe(point)
            self.cost["slots"] += bank.width
            self.cost["shadow_slots"] += bank.width*i

    def act(self, pairs: list[tuple[int,int]]) -> Offer:
        """Select an actual move and an optional clarification before seeing any reply."""
        if (self.pending is not None or len(pairs)!=6 or self.step>=16 or
                self.moves!=32+2*self.step):
            raise ValueError("Bad action sequence")
        self.step += 1
        self.cost["actions"] += 1
        self.pending = ()
        first = self.main.votes(pairs[0])
        action = answer(first,self.action_code)
        if self.done or self.stage=="sleep":
            return Offer(action,None,None)
        if self.stage=="watch" and (self.step%2==0 or self.arm=="locked"):
            return Offer(action,None,None)
        v = [first]+[self.main.votes(p) for p in pairs[1:]]
        if self.stage=="learn":
            ev = self.r.race
            votes = alternatives(v,32)
            probability = votes @ ev.mass
            j = int(np.abs(probability-.5).argmin())
            guess = int(probability[j]>.5)
            action = int(votes[0,int(ev.mass.argmax())])
            self.pending = (guess,votes[j].copy())
            self.cost["program_votes"] += 6*528
        elif self.stage=="watch":
            # No access to inactive banks. Favor roughly balanced near histories.
            j = min(range(6),key=lambda i:abs((v[i]&0x5555).bit_count()-4))
            guess = answer(v[j],self.current)
            self.pending = (guess,None)
        else:
            old = [self.shadow.votes(p) for p in pairs] if self.shadow else v
            new = [answer(t,self.r.candidate) for t in v]
            rival = [answer(t,self.current) for t in old]
            j = (next((i for i in range(6) if new[i]!=rival[i]),0)
                 if self.current>=0 else 0)
            guess = new[j]
            self.pending = (guess,rival[j])
        return Offer(action,j,guess)

    def _resume(self, outcome: str) -> None:
        r = self.r
        r.race = None
        r.candidate = -1
        r.alarm = 0.
        r.mode = "watch" if self.current>=0 else "sleep"
        if r.mode=="sleep":
            r.pause = 3
        if self.stage=="check" and self.shadow is not None:
            self.main = self.shadow
        self.shadow = None
        self.action_code = self.current
        self.done = True
        self.result = outcome
        self.cost[outcome] += 1

    def _commit(self) -> None:
        r = self.r
        code = r.candidate
        if code==self.archive:
            route = r.prior
            self.cost["wake_version"] += 1
        else:
            route = self.memory.write(code,self.x)
        if route is None:
            self._resume("blocked")
            return
        if self.current>=0:
            self.cost["replaced"] += 1
            self.cost["closed"] += int(depth(code)<depth(self.current))
            self.cost["expanded"] += int(depth(code)>depth(self.current))
            if r.prior>=0 and code!=self.archive:
                self.cost["evictions"] += 1
        r.prior = r.route if self.arm!="forget" else -1
        r.route = route
        self.current = code
        self.shadow = None
        self._resume("accept")
        self._footprint()

    def receipt(self, correct: bool | None) -> None:
        if self.pending is None or self.moves!=32+2*self.step:
            raise ValueError("Missing choice or white reply")
        if not self.pending:
            if correct is not None:
                raise ValueError("Unpurchased verdict")
            self.pending = None
            return
        if type(correct) is not bool:
            raise ValueError("Missing purchased verdict")
        guess,other = self.pending
        self.pending = None
        self.cost[self.stage] += 1
        r = self.r
        if self.stage=="watch":
            r.alarm = max(0.,r.alarm+(LOG_HIT if correct else LOG_MISS))
            if r.alarm>=3.6:
                self.cost["alarm"] += 1
                self.result = "alarm"
                self.done = True
                r.mode = "learn"
                r.alarm = 0.
        elif self.stage=="learn":
            winner = r.race.update(32,other,guess^int(not correct))
            if winner is not None:
                r.race = None
                if winner==self.current:
                    self._resume("retained")
                    return
                r.candidate = winner
                self.cost["nominated"] += 1
                if self.arm=="instant":
                    self._commit()
                else:
                    self.action_code = winner
                    r.mode = "check"
                    self.done = True
                    self.result = "propose"
            elif r.race.paid==48:
                self._resume("exhausted")
        else:
            self.check_n += 1
            self.check_e += math.log(1.88 if correct else .12)
            if self.current>=0 and guess!=other:
                self.margin += 1 if correct else -1
            if self.check_e>=math.log(16.) and (self.current<0 or self.margin>=3):
                self._commit()
            elif self.check_n==12:
                self._resume("rejected")

