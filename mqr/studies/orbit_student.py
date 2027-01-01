"""E10. Protected online choices over a finite set of causal write locations."""
from __future__ import annotations

from copy import deepcopy
from itertools import combinations, product

import numpy as np

from mqr.studies.compose_student import sign, snapshot_query
from mqr.studies.factor_student import orthogonal_fit
from mqr.studies.relay_language import lexemes
from mqr.studies.relay_student import Query
from mqr.studies.weave_named import Named

SLOTS = (0, 1, 2)
MODES = ('locked', 'fixed', 'grow', 'plain', 'compact', 'active')
GROUPS = tuple((i,) for i in SLOTS) + tuple(combinations(SLOTS, 2))
TERMS = tuple(tuple(zip(g, cols)) for g in GROUPS for cols in product(range(4), repeat=len(g)))
IDS = tuple(np.array([i for i, t in enumerate(TERMS) if tuple(k for k, _ in t) == g])
            for g in GROUPS)
ATOM = np.array([[sum(j == a for _, j in term)/len(term) for a in range(4)] for term in TERMS])
USES = tuple(tuple(i for i, _ in t) for t in TERMS)


def features(bits: np.ndarray) -> np.ndarray:
    """[N,3,4] signed previous predictions, zero for physically missing slots."""
    if bits.ndim != 3 or bits.shape[1:] != (3, 4) or not np.isin(bits, (-1, 0, 1)).all():
        raise ValueError('Unexpected state dictionary')
    # Compute out of row order, without reading any other sample in a window.
    n = len(bits)
    return np.column_stack([bits.reshape(n, 12)] + [
        (bits[:, i, :, None]*bits[:, j, None, :]).reshape(n, 16) for i, j in GROUPS[3:]
    ]).astype(int)


def residual(x: np.ndarray, code: int) -> np.ndarray:
    """One-based signed index, zero means the native question bias only."""
    if code == 0:
        return np.zeros(len(x), dtype=int)
    return (1 if code > 0 else -1)*x[:, abs(code)-1]


def compete(codes: list[int], correlation: np.ndarray, paid: int, gains: np.ndarray,
            awake: set[int], stored: set[int]) -> tuple[int, list[dict]]:
    """Four independent paired monitor windows. Never fit a direction on these outcomes."""
    if gains.shape != (4, len(codes)+1) or not np.isfinite(gains).all() or paid <= 0:
        raise ValueError('Incomplete validation')
    used = [set(USES[abs(c)-1]) for c in codes]
    local = [0] + [i+1 for i, u in enumerate(used) if u <= stored]
    incumbent = max(local, key=lambda k: gains[:, k].mean())
    best, value, rows = 0, 0., []
    for j, (c, needed) in enumerate(zip(codes, used), 1):
        add = sorted(needed - stored)
        wake = sorted((needed & stored) - awake)
        ref = incumbent if add else 0
        difference = gains[:, j]-gains[:, ref]
        se = float(difference.std(ddof=1)/2)
        score = float(difference.mean()-.5*se-.03*len(add)-.01*len(wake))
        train = int((paid+abs(correlation[abs(c)-1]))//2)
        valid = int(np.rint(gains[:, j].sum()*4))
        ok = train*8 >= 7*paid and valid >= 14 and score > 0
        rows.append(dict(code=c, train=train, valid=valid, add=add, wake=wake,
                         reference=ref, error=se, score=score, eligible=bool(ok)))
        if ok and score > value:
            best, value = c, score
    return best, rows


class Orbit:
    """Late-query student. Registered read functions are immutable on the prediction cube."""

    def __init__(self, source: Named, mode: str = 'grow'):
        if mode not in MODES or source.book.base.search.selected != 4:
            raise ValueError('Expected an E9 student with the four-write gate')
        self.source, self.mode = source, mode
        self.w = np.zeros((len(TERMS), source.w.shape[1]))
        self.c = np.empty((0, self.w.shape[1]))
        self.codes: list[int] = []
        self.aliases: list[tuple[str, ...]] = []
        self.stored = set(SLOTS if mode == 'fixed' else (0,))
        self.awake = self.stored.copy()
        self.folded = mode == 'compact'
        self.ledger: list[dict] = []
        self.usage = np.zeros(4)
        self.busy = False

    @property
    def shadow(self) -> tuple[int, ...]:
        return (0,) if self.mode == 'locked' else SLOTS

    def check(self) -> float:
        target = np.zeros((len(self.codes), len(TERMS)))
        for i, code in enumerate(self.codes):
            target[i, abs(code)-1] = np.sign(code)
            if not set(USES[abs(code)-1]) <= self.stored:
                raise ArithmeticError('A published write path is missing')
        err = float(np.max(np.abs(self.c @ self.w.T - np.repeat(target, 2, axis=0)), initial=0.))
        if not np.isfinite(err) or err > 1.e-8:
            raise ArithmeticError('An old answer function drifted')
        return err

    def locate(self, query: Query, body: str) -> int | None:
        """Exact protected keys first. Unseen wording needs a unique registered identifier."""
        if not self.codes:
            return None
        distance = np.linalg.norm(self.c[:, 1:]-query.cue, axis=1)
        if distance.min() < 1e-6:
            return int(distance.argmin()//2)
        tokens = set(lexemes(body))
        match = [j for j, common in enumerate(self.aliases) if tokens.intersection(common)]
        if len(match) != 1:
            return None
        return match[0]

    def code(self, index: int) -> int:
        """Decode the deployed matrix rather than looking up the saved target."""
        v = self.w @ self.c[2*index]
        i = int(np.abs(v).argmax())
        return int(np.sign(v[i])*(i+1))

    def predict(self, bits: np.ndarray, query: Query, body: str) -> np.ndarray:
        """Return [-1,0,1] residuals for an exercise in the new lesson interface."""
        pos = self.locate(query, body)
        code = self.code(pos) if pos is not None else 0
        if code and not np.all(np.abs(bits[:, USES[abs(code)-1], :]) == 1):
            raise ValueError('Late recall requires this history to have been written')
        return residual(features(bits), code)

    def respond(self, frame, query: Query, body: str) -> np.ndarray:
        """Mixed old and new requests. Unrecognized text goes back to E9."""
        if (self.source.original(query) or
                np.any(np.linalg.norm(self.source.c[:, 1:]-query.cue, axis=1) < 1e-6)
                or self.locate(query, body) is None):
            return self.source.response(frame.base, query, body)
        return query.bias+self.predict(frame.bits, query, body)

    def _publish(self, code: int, prompts: tuple, words: tuple[str, str]) -> tuple[str, float]:
        """Return a true no-op on infeasible protection, duplicate binding or weak evidence."""
        if not code:
            return 'freeze', 0.
        rows = np.stack([np.r_[1., q.cue] for q in prompts])
        common = set(lexemes(words[0])).intersection(lexemes(words[1]))
        # Remove vocabulary already present in the old paired prompts.
        common.difference_update(("by", "and", "black", "white", "do", "the", "rule"))
        for alias in self.source.aliases:
            common.difference_update(alias)
        if (not common or len(self.codes) >= 64 or
                any(set(a) & common for a in self.aliases) or
                any(self.source.original(q) or self.locate(q, w) is not None or
                    np.any(np.linalg.norm(self.source.c[:, 1:]-q.cue, axis=1) < 1e-6)
                    for q, w in zip(prompts, words))):
            return 'freeze', 0.
        target = np.zeros((2, len(TERMS)))
        target[:, abs(code)-1] = np.sign(code)
        try:
            delta = orthogonal_fit(self.w, self.c, rows, target)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            return 'freeze', 0.
        prev = self.w, self.c, self.stored, self.awake
        needed = set(USES[abs(code)-1])
        action = 'expand' if needed-self.stored else ('wake' if needed-self.awake else 'reuse')
        self.w, self.c = self.w+delta, np.vstack((self.c, rows))
        self.codes.append(code)
        self.stored = self.stored | needed
        self.awake = {0} | needed if self.mode != 'fixed' else self.stored.copy()
        try:
            self.check()
        except ArithmeticError:
            self.w, self.c, self.stored, self.awake = prev
            self.codes.pop()
            return 'freeze', 0.
        self.aliases.append(tuple(sorted(common)))
        self.usage += len(needed)*ATOM[abs(code)-1]
        return action, float(np.linalg.norm(delta))


class Trial:
    """Twelve 16-row windows. Accept only post-action Boolean feedback, once per window."""

    def __init__(self, student: Orbit, seed: int):
        if student.busy:
            raise RuntimeError('Unfinished transaction')
        self.rng = np.random.default_rng(seed)
        student.busy = True
        self.student = student
        self.prompts, self.words, self.trace = [], [], []
        self.groups = IDS[:1] if student.mode == 'locked' else IDS
        self.evidence = np.zeros(len(TERMS), dtype=int)
        self.prior = ATOM @ student.usage/max(1., float(student.usage.sum()))
        if student.mode == 'plain':
            self.prior.fill(0.)
        self.choices: list[int] = []
        self.proposal = self.paid = 0
        self.stop = False
        self.pending = self.result = None
        self.monitor: list[np.ndarray] = []

    def offer(self, bits: np.ndarray, q: Query, body: str) -> tuple[np.ndarray, np.ndarray]:
        j = len(self.trace)
        if (self.pending is not None or j >= 12 or bits.shape != (16, 3, 4)
                or not np.all(np.abs(bits[:, self.student.shadow]) == 1)):
            raise ValueError('Need a fresh window of observed predictions')
        q = snapshot_query(q, self.student.source.book.base.keys)
        if not isinstance(body, str) or not body or abs(q.bias) >= 1.:
            raise ValueError('A native ternary residual must be able to select either action')
        x = features(bits)
        if self.student.mode == 'locked':
            x[:, 4:] = 0
        if j in (0, 8):
            self.prompts.append(q)
            self.words.append(body)
        elif (not np.array_equal(self.prompts[-1].cue, q.cue) or self.words[-1] != body
              or self.prompts[-1].bias != q.bias or self.prompts[-1].scale != q.scale):
            raise ValueError('Question changed before a wording boundary')
        a = sign(q.bias+residual(x, self.proposal))
        count = 4 if j >= 8 else (0 if self.stop else 2)
        mask = self.rng.permutation(16) < count
        self.pending = (x[mask], mask.copy(), a.copy(), q.bias)
        return a, mask

    def _update(self) -> None:
        score = np.abs(self.evidence)*(1.+self.prior/(1.+self.paid/4))
        chosen = [int(g[score[g].argmax()]) for g in self.groups]
        self.choices = [i+1 if self.evidence[i] >= 0 else -i-1 for i in chosen]
        self.proposal = self.choices[int(score[chosen].argmax())]
        top = np.sort(np.abs(self.evidence))[-2:]
        if (self.student.mode == 'active' and self.paid >= 8 and top[1]-top[0] >= 4
                and self.paid-top[1] <= 2):
            self.stop = True

    def feedback(self, correct: list[bool]) -> dict:
        if self.pending is None:
            raise RuntimeError('No committed actions')
        x, mask, a, bias = self.pending
        if (not isinstance(correct, list) or not all(type(v) is bool for v in correct)
                or len(correct) != len(x)):
            raise ValueError('Expected one Boolean per purchased action')
        y = np.where(correct, a[mask], -a[mask])
        self.pending = None
        j, s = len(self.trace), self.student
        before = self.proposal
        if j < 8 and len(y):
            self.evidence += x.T @ y
            self.paid += len(y)
            self._update()
        if j >= 8:
            self.monitor.append(np.array([np.mean(sign(bias+residual(x, c)) == y)
                                          for c in [0]+self.choices]))
        row = dict(n=len(y), rows=np.flatnonzero(mask).tolist(), correct=correct.copy(),
                   before=before, after=self.proposal, hits=sum(correct), actions=a.tolist())
        self.trace.append(row)
        if j == 11:
            metrics = np.stack(self.monitor)
            code, candidates = compete(self.choices, self.evidence, self.paid, metrics, s.awake, s.stored)
            action, step = s._publish(code, tuple(self.prompts), tuple(self.words))
            self.result = dict(action=action, step=step, code=code if action != 'freeze' else 0,
                               paid=self.paid+16, teaching=self.paid, candidates=candidates,
                               monitor=metrics.tolist(), drift=s.check(), stored=sorted(s.stored),
                               awake=sorted(s.awake), dormant=sorted(s.stored-s.awake))
            s.ledger.append(deepcopy(self.result))
            s.busy = False
        return deepcopy(row)
