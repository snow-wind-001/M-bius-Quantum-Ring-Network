"""E7. Bounded open-ended readouts over protected working memory and paid hypotheses."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from mqr.studies.relay_student import Query, WriteSearch, design, fit_step


def sign(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1, -1)


def snapshot_query(q: Query, keys: list[np.ndarray]) -> Query:
    """Validate an external query and isolate it from later caller mutations."""
    cue = np.array(q.cue, copy=True)
    if (cue.ndim != 1 or cue.dtype.kind != 'f' or not np.isfinite(cue).all()
            or not np.isclose(np.linalg.norm(cue), 1.)
            or (keys and (keys[0].shape != cue.shape or keys[0].dtype != cue.dtype))
            or not np.isfinite([q.bias, q.scale]).all() or q.scale <= 0):
        raise ValueError('Invalid question')
    cue.flags.writeable = False
    return Query(cue, float(q.bias), float(q.scale))


def boolean_basis(count: int) -> np.ndarray:
    """All distinct two-input tables over count atoms, including unary and constant."""
    if count < 2:
        return np.empty((0, 3), dtype=int)
    # Canonicalize unary and constant projections without enumerating 2**count inputs.
    out, seen = [], set()
    for i, j in combinations(range(count), 2):
        for t in range(16):
            if t in (0, 15):
                key = ('bias', t)
            elif t in (3, 12, 5, 10):
                key = ('one', i if t in (3, 12) else j, t in (10, 12))
            else:
                key = ('pair', i, j, t)
            if key not in seen:
                seen.add(key)
                out.append((i, j, t))
    return np.asarray(out, dtype=int)


def evaluate_tables(bits: np.ndarray, programs: np.ndarray) -> np.ndarray:
    """Signed [batch,atoms] predictions -> signed [batch,hypotheses]."""
    i, j, t = programs.T
    cells = (bits[:, i] > 0).astype(int)*2 + (bits[:, j] > 0)
    return 2*((t >> cells) & 1)-1


def separating_rows(votes: np.ndarray) -> np.ndarray:
    """Greedily split still tied hypotheses using visible predictions only."""
    n, k = votes.shape
    choices = []
    groups = np.zeros(k, dtype=int)
    for _ in range(n):
        # Pair count separated by each row = sum of positives times negatives per group.
        high = (votes > 0).astype(int) @ (groups[:, None] == np.unique(groups))
        gain = (high*(np.bincount(groups)-high)).sum(1)
        idx = int(np.argmax(gain))
        if gain[idx] == 0:
            break
        choices.append(idx)
        groups = np.unique(2*groups+(votes[idx] > 0), return_inverse=True)[1]
    return np.asarray(choices, dtype=int)


def null_update(w: np.ndarray, contexts: np.ndarray, target: np.ndarray) -> tuple:
    """Minimum Frobenius step reaching a new column while keeping every old one.

    contexts has n+1 rows and n+2 columns. w has shape [features,n+1].
    """
    old, c = contexts[:-1], contexts[-1]
    z = c.copy()
    if len(old):
        z -= old.T @ np.linalg.solve(old @ old.T, old @ c)
    if z @ c < 1e-10:
        raise ValueError('No free protected direction')
    padded = np.column_stack((w, np.zeros(len(w))))
    step = np.outer(target-padded @ c, z/(z @ c))
    result = padded+step
    if not np.allclose(result @ contexts.T, np.column_stack((w @ old[:, :-1].T, target)),
                       atol=1e-10, rtol=0):
        raise ArithmeticError('Old function or new target drifted')
    return result, float(np.linalg.norm(step))


@dataclass
class Rule:
    kind: str
    program: tuple[int, int, int] | None = None


@dataclass
class Witness:
    query: Query
    state: np.ndarray
    y: np.ndarray
    minimum: np.ndarray


class Student:
    """Transaction-based learner. A unit is one teacher-supplied group of paraphrases.

    A query is just (cue, original bias, logit scale). Rule identities never enter.
    """
    def __init__(self, width: int = 32, policy: str = 'active', *, seed: int = 0,
                 slots: int = 24, programs: bool = True, prior: bool = True,
                 credit: bool = True, protected: bool = True):
        if policy not in ('active', 'random', 'full', 'matched', 'reuse', 'cheap'):
            raise ValueError('Unknown feedback policy')
        self.width, self.policy, self.limit = width, policy, slots
        self.programs, self.prior, self.credit, self.protected = programs, prior, credit, protected
        self.rng = np.random.default_rng(seed)
        self.search = WriteSearch(width)
        self.rules: list[Rule] = []
        self.atoms: list[int] = []
        self.w = np.zeros(((width+1)**2, 1))
        self.anchors: list[Witness] = []
        self.keys: list[np.ndarray] = []
        self.binding: list[int] = []
        self.sealed = 0
        self.memo = {}
        self.pending: dict[bytes, tuple] = {}
        self.verified = {}
        self.paid = self.follow_paid = self.peak = self.probes = 0
        self.log, self.operations = [], []
        self.work = None

    def contexts(self, n: int) -> np.ndarray:
        return np.column_stack((np.full(n, .25), np.eye(n)*np.sqrt(1-.25**2)))

    def columns(self) -> np.ndarray:
        return self.w @ self.contexts(len(self.rules)).T

    def atom_bits(self, x: np.ndarray) -> np.ndarray:
        return sign(x @ self.columns()[:, self.atoms])

    def outputs(self, x: np.ndarray) -> np.ndarray:
        """All current behavior scores without the question-specific native bias."""
        out = x @ self.columns()
        bits = sign(out[:, self.atoms])
        for j, rule in enumerate(self.rules):
            if rule.program is not None:
                out[:, j] = evaluate_tables(bits, np.array([rule.program]))[:, 0]
        return out

    def retrieve(self, q: Query) -> tuple[int, bool]:
        key = q.cue.tobytes()
        if key in self.memo:
            return self.memo[key]
        if not self.keys:
            return -1, False
        keys = np.stack(self.keys)
        delta = keys-q.cue
        dist = np.sum(delta**2, axis=1)
        j = int(dist.argmin())
        exact = dist[j] < 1e-12
        if not exact:
            rows = []
            for k in sorted(set(self.binding)):
                group = keys[np.array(self.binding) == k]
                if len(group) >= 2:
                    rows.extend(group-group.mean(0))
            if rows:
                d = np.stack(rows)
                proj = d @ delta.T
                dist -= np.sum(proj*np.linalg.solve(d @ d.T+.01*np.eye(len(d)), proj), axis=0)
                j = int(dist.argmin())
        ans = self.binding[j], bool(exact)
        if exact:
            self.memo[key] = ans
        return ans

    def score(self, x: np.ndarray, q: Query) -> np.ndarray:
        """Standalone deployment, with no access to current lesson or recent context."""
        k, _ = self.retrieve(q)
        return q.bias + (self.outputs(x)[:, k] if k >= 0 else np.zeros(len(x)))

    def begin(self) -> None:
        if self.work is not None:
            raise RuntimeError('Unfinished lesson')
        basis = boolean_basis(len(self.atoms) if self.programs else 0)
        self.work = dict(tables=basis, errors=np.zeros(len(basis), dtype=int),
                         linear=np.zeros(2*self.width), dense=np.zeros(len(self.w)),
                         shadow=None, bank=[], history=[], n=0, gram=.75*np.eye(self.width*2),
                         rhs=np.zeros(2*self.width), changes=0, hits=[0, 0], tried=0)

    def _votes(self, x: np.ndarray) -> np.ndarray:
        return evaluate_tables(self.atom_bits(x), self.work['tables'])

    def _predict(self, x: np.ndarray, rule: Rule, q: Query) -> np.ndarray:
        if rule.kind == 'table':
            return q.bias+evaluate_tables(self.atom_bits(x), np.array([rule.program]))[:, 0]
        if rule.kind == 'linear':
            return q.bias+x[:, 1:1+self.width*2] @ self.work['linear']
        return q.bias+x @ self.work['dense']

    def predict(self, states: dict, q: Query) -> np.ndarray:
        """Primary action for this unit before requesting feedback."""
        x = design(states[self.search.selected])
        current = self.work['shadow']
        return sign(self.score(x, q) if current is None else self._predict(x, current, q))

    def request(self, states: dict) -> np.ndarray:
        """Only current views and the paid past are available, never current labels."""
        w = self.work
        if self.policy == 'full' or self.search.probes or len(w['tables']) == 0:
            return np.ones(16, dtype=bool)
        x = design(states[self.search.selected])
        votes = self._votes(x)
        if w['n'] == 0 and self.policy == 'reuse' and self.verified:
            known = np.isin(w['tables'][:, 2], list(self.verified))
            preferred = separating_rows(votes[:, known])
            count = min(16, max(4, len(preferred)))
        elif w['n'] == 0:
            preferred = separating_rows(votes)
            count = min(16, max(8, len(preferred)))
        elif w['shadow'].program is not None:
            i, j, code = w['shadow'].program
            # Transfer only successful prequential verification on OTHER pairs.
            credits = sum(c for a, b, c in self.verified.get(code, []) if (a, b) != (i, j))
            budget = 16-min(12, credits) if self.credit else 16
            if self.policy == 'cheap':
                budget = 4
            own = sum(t['n'] for t in w['history'] if t['program'] == (i, j, code)
                      and t['correct'] >= .875*t['n'])
            preferred = separating_rows(votes[:, w['errors'] <= w['errors'].min()+1])
            count = min(16, max(4, budget-own, len(preferred)))
        else:
            return np.ones(16, dtype=bool)
        perm = self.rng.permutation(16)
        idx = perm if self.policy == 'random' else np.concatenate(
            (preferred, perm[~np.isin(perm, preferred)]))
        return np.isin(np.arange(16), idx[:count])

    def observe(self, states: dict, q: Query, y: np.ndarray, action: np.ndarray) -> None:
        """Only the bought signed rows may contribute to the fit or validation."""
        if (self.work is None or y.shape != (16,) or not np.isin(y, (-1, 0, 1)).all()
                or not y.any() or not np.array_equal(action, self.predict(states, q))):
            raise ValueError('Invalid primary feedback or action')
        w = self.work
        mask = y != 0
        if self.search.probes and not mask.all():
            raise ValueError('Gate search needs full windows')
        x = design(states[self.search.selected])[mask]
        true = y[mask]
        n = len(true)
        previous = w['shadow']
        stats = dict(n=n, correct=int(np.sum(action[mask] == true)),
                     program=previous.program if previous is not None else None,
                     old=None if previous is None else previous.kind)
        if previous is not None:
            for i, name in enumerate(('linear', 'dense')):
                w['hits'][i] += int(np.sum(sign(self._predict(x, Rule(name), q)) == true))
            w['tried'] += n
        w['n'] += n
        self.paid += n
        w['history'].append(stats)
        w['bank'].append((q, {k: v[mask].copy() for k, v in states.items()
                              if self.search.probes or k == self.search.selected}, true.copy()))
        raw = x[:, 1:1+2*self.width]
        w['gram'] += raw.T @ raw
        w['rhs'] += raw.T @ true
        w['linear'] = np.linalg.solve(w['gram'], w['rhs'])
        dirs = list(self.columns()[1:1+self.width*2, self.atoms].T) if self.prior else []
        step = fit_step(x, true-q.bias-x @ w['dense'], np.ones(1), dirs)[:, 0]
        w['dense'] += step
        stats.update(dense_step=float(np.linalg.norm(step)), directions=len(dirs))
        if len(w['tables']):
            w['errors'] += np.sum(self._votes(x) != true[:, None], axis=0)
        self.search.update(states, true)
        # Early gate choices may differ. Refit the small linear shadow only on bought rows.
        if self.search.seen <= 64 and len(self.rules) == 0 and w['n'] <= 64:
            raw = np.vstack([design(s[self.search.selected])[:, 1:1+2*self.width]
                             for _, s, _ in w['bank']])
            w['gram'] = .75*np.eye(self.width*2)+raw.T @ raw
            w['rhs'] = raw.T @ np.concatenate([z for _, _, z in w['bank']])
            w['linear'] = np.linalg.solve(w['gram'], w['rhs'])
        best = Rule('linear' if not w['tried'] or w['hits'][0] >= w['hits'][1] else 'dense')
        if len(w['tables']) and w['errors'].min() <= w['n']*.125:
            tied = np.flatnonzero(w['errors'] == w['errors'].min())
            if self.policy == 'reuse':
                known = tied[np.isin(w['tables'][tied, 2], list(self.verified))]
                if len(known):
                    tied = known
            p = tuple(int(k) for k in w['tables'][tied[0]])
            best = Rule('table', p)
        w['shadow'] = best
        if previous is not None and previous != best:
            w['changes'] += 1
        stats['next'] = best.kind
        cost = sum(v.nbytes for v in w.values() if isinstance(v, np.ndarray))
        cost += sum(q.cue.nbytes + y.nbytes + sum(x.nbytes for x in s.values())
                    for q, s, y in w['bank'])
        self.peak = max(self.peak, cost)

    def _bind(self, q: Query, slot: int) -> None:
        prev, exact = self.retrieve(q)
        if exact and prev != slot:
            raise ValueError('An already published wording cannot be silently reassigned')
        if not exact:
            if len(self.keys) >= 5*self.limit:
                raise ValueError('Query capacity exhausted')
            self.keys.append(q.cue.copy())
            self.binding.append(slot)
            self.memo.clear()

    def check(self) -> float:
        """Real routed scores on every retained state, after the finite update."""
        minimum = float('inf')
        for record in self.anchors:
            margin = record.y*self.score(design(record.state), record.query)
            minimum = min(minimum, float(np.min(margin-record.minimum)))
        return minimum

    def publish(self) -> dict:
        """Commit an expandable, orthogonally protected readout or retain the old snapshot."""
        w = self.work
        if not w or not w['bank'] or self.search.probes:
            raise RuntimeError('No settled lesson or gate')
        actual = np.concatenate([a for _, _, a in w['bank']])
        x = np.vstack([design(s[self.search.selected]) for _, s, _ in w['bank']])
        rule = w['shadow']
        old = self.outputs(x)
        bias = np.concatenate([np.full(len(a), q.bias) for q, _, a in w['bank']])
        fit = sign(np.concatenate([self._predict(design(s[self.search.selected]), rule, q)
                                   for q, s, _ in w['bank']]))
        current = float(np.mean(fit == actual))
        eligible = np.mean(sign(old+bias[:, None]) == actual[:, None], axis=0)
        best = int(eligible.argmax()) if len(eligible) else None
        reuse = best is not None and eligible[best] >= max(.875, current-.02)
        slot = best if reuse else len(self.rules)
        operation = 'reuse' if reuse else rule.kind
        keys = {q.cue.tobytes(): q for q, _, _ in w['bank']}
        if (slot >= self.limit or (not reuse and current < .80)
                or any(self.retrieve(q)[1] and self.retrieve(q)[0] != slot for q in keys.values())
                or len(self.keys)+sum(not self.retrieve(q)[1] for q in keys.values()) > 5*self.limit):
            operation = 'freeze'
        # A new program has to predict enough bought actions BEFORE their release.
        evidence = [r for r in w['history'] if r['program'] == rule.program and rule.program]
        tested = sum(r['n'] for r in evidence)
        hits = sum(r['correct'] for r in evidence)
        if operation == 'table' and (tested < 8 or hits < .80*tested):
            operation = 'freeze'
        report = dict(operation=operation, rule=rule.program, attempts=len(w['history']),
                      shadow_changes=w['changes'], labels=w['n'], pretest=tested, hits=hits,
                      fit=current, windows=w['history'], step=0., floor=None)
        if operation != 'freeze':
            saved = (self.w, len(self.rules), len(self.keys), len(self.atoms))
            try:
                if not reuse:
                    v = np.zeros(len(self.w))
                    if rule.kind == 'linear':
                        v[1:1+2*self.width] = w['linear']
                    elif rule.kind == 'dense':
                        v = w['dense']
                    c = self.contexts(slot+1)
                    if self.protected:
                        self.w, report['step'] = null_update(self.w, c, v)
                    else:
                        padded = np.column_stack((self.w, np.zeros(len(self.w))))
                        update = np.outer(v-padded @ c[-1], c[-1])
                        self.w = padded+update
                        report['step'] = float(np.linalg.norm(update))
                    self.rules.append(rule)
                    if rule.kind == 'linear' and len(self.atoms) < 6:
                        self.atoms.append(slot)
                for query in keys.values():
                    self._bind(query, slot)
                slack = self.check()
                if self.protected and (slack < -1e-8 or not np.isfinite(self.w).all()):
                    raise ArithmeticError('Protected transaction failed')
                report['floor'] = None if not np.isfinite(slack) else slack
            except Exception:
                self.w, r, k, a = saved
                del self.rules[r:], self.keys[k:], self.binding[k:], self.atoms[a:]
                self.memo.clear()
                raise
            for query in keys.values():
                selected = [(s[self.search.selected], a) for q, s, a in w['bank']
                            if np.array_equal(query.cue, q.cue)]
                state = np.vstack([t[0] for t in selected])
                y = np.concatenate([t[1] for t in selected])
                margin = y*self.score(design(state), query)
                ids = np.flatnonzero(margin > 1e-7)[:3]
                if len(ids):
                    self.anchors.append(Witness(query, state[ids], y[ids], .35*margin[ids]))
            if operation == 'table' and hits >= .875*tested:
                i, j, code = rule.program
                self.verified.setdefault(code, []).append((i, j, min(12, hits)))
        self.work = None
        self.operations.append(report)
        return report

    def follow(self, x: np.ndarray, q: Query) -> tuple[np.ndarray, np.ndarray]:
        """Return action and requests on the actually visited follow-up branch."""
        _, exact = self.retrieve(q)
        take = np.ones(len(x), dtype=bool)
        if self.policy != 'full' and exact:
            take = np.arange(len(x)) % 8 == 0
        return sign(self.score(x, q)), take

    def confirm(self, state: np.ndarray, q: Query, y: np.ndarray) -> None:
        """Only associate auxiliary tasks to existing skills, never add from unlabelled data."""
        if (state.ndim != 3 or state.shape[1:] != (2, self.width)
                or y.shape != (len(state),) or not np.isin(y, (-1, 0, 1)).all()
                or not np.isfinite(state).all() or not np.isfinite(q.cue).all()
                or q.cue.ndim != 1 or (self.keys and self.keys[0].shape != q.cue.shape)
                or not np.isfinite([q.bias, q.scale]).all() or q.scale <= 0):
            raise ValueError('Invalid paid follow-up')
        selected = y != 0
        self.follow_paid += int(selected.sum())
        if not selected.any():
            return
        key = q.cue.tobytes()
        a, b = self.pending.get(key, ([], []))
        a.extend(t.copy() for t in state[selected])
        b.extend(y[selected])
        self.pending[key] = (a, b)
        if len(b) >= 16:
            votes = sign(q.bias+self.outputs(design(np.stack(a))))
            if votes.shape[1]:
                hits = np.mean(votes == np.asarray(b)[:, None], axis=0)
                if hits.max() >= .875 and np.sum(hits >= hits.max()-.125) == 1:
                    choice = int(hits.argmax())
                    old, exact = self.retrieve(q)
                    if exact and old != choice:
                        idx = int(np.argmin(np.linalg.norm(np.stack(self.keys)-q.cue, axis=1)))
                        anchored = any(np.array_equal(t.query.cue, self.keys[idx]) for t in self.anchors)
                        action = 'protected'
                        if not anchored:
                            self.binding[idx] = choice
                            self.memo.clear()
                            if self.protected and self.check() < -1e-8:
                                self.binding[idx] = old
                                self.memo.clear()
                            else:
                                action = 'rebound'
                        self.log.append(dict(action=action, index=idx, old=old, candidate=choice,
                                             n=len(b), hits=int((votes[:, choice] == b).sum())))
                    else:
                        self._bind(q, choice)
                    del self.pending[key]
            if key in self.pending and len(b) > 48:
                self.pending[key] = (a[-48:], b[-48:])

    def cost(self) -> dict:
        return dict(weights=self.w.size, context_bytes=self.contexts(len(self.rules)).nbytes,
                    state_bytes=2*self.width*8, weight_bytes=self.w.nbytes, slots=len(self.rules),
                    atoms=len(self.atoms), keys=len(self.keys), protection_bytes=sum(
                        a.state.nbytes+a.minimum.nbytes+a.y.nbytes for a in self.anchors),
                    cues=sum(q.nbytes for q in self.keys), shadow_peak=self.peak,
                    queue_bytes=sum(sum(x.nbytes for x in a)+len(b)*8 for a, b in self.pending.values()),
                    gate_probe=self.search.peak, primary=self.paid, follow=self.follow_paid)
