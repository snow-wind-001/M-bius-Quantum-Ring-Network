"""E11 exploratory stable-vs-shifted forks. No change to the formal E11 learner."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import copy
import json
import os
from pathlib import Path

import numpy as np

from experiments import stride_online as main
from mqr.studies.stride_student import Candidate, K, Student, key, structure, value

ARMS = ('reset', 'factor', 'qwen', 'bag', 'cautious')
CONDITIONS = ('stable', 'shifted')
FIELDS = ('paid', 'cost', 'qualified', 'false_release', 'unpublished', 'after2', 'score', 'capped')
PLAN = main.ROOT/'analysis/stride_shift.md'
OUTPUT = main.ROOT/'analysis/results/stride_shift.json'
LOCK = 'd37c9243ef4fb85626002f8aba2db9de48b59c8614db232dfbd1fdc9949f90fb'


def cycle(seed: int) -> list[int]:
    """Uniform five-cycle shared by all eight shifted forks. Evaluator side only."""
    order = np.random.default_rng([seed, 11651]).permutation(5)
    mapping = np.empty(5, dtype=int)
    mapping[order] = np.roll(order, -1)
    return mapping.tolist()


def change(rule: tuple, mapping: list[int]) -> tuple:
    """Move both endpoints, preserving within-block axis and original polarity."""
    a, b, s = rule
    if not s or a//2 == b//2:
        raise ValueError('Only held-out clean programs can be reassigned')
    return 2*mapping[a//2]+a % 2, 2*mapping[b//2]+b % 2, s


def two_hot(pair: tuple[int, int]) -> np.ndarray:
    cue = np.zeros(10)
    cue[list(pair)] = 1.
    return cue


def bag_prior(s: Student, pair: tuple[int, int]) -> np.ndarray:
    """Use only two overt words and the previously registered anonymous atom pairs."""
    rows = np.zeros((2*len(s.codes), 11))
    for names, i in s.bindings.items():
        rows[2*i, 1:] = two_hot(names)
    return structure('qwen', pair, two_hot(pair), rows, s.counts, s.codes)


class Guard(Candidate):
    """Lock the initial signed explanation. Withdraw its prior on first contradiction."""

    def __init__(self, current: Candidate):
        super().__init__(current.prompts[0], np.full(K, 1/K))
        self.log_prior = current.log_prior.copy()
        self.first = 0
        self.reset_at = 0

    def settle(self, x: np.ndarray, y: np.ndarray, stored: set[int], bias: float) -> None:
        if self.j < 8 and len(y) and not self.reset_at:
            if not self.j:
                # All requests are already committed. Only the two paid labels enter.
                tentative = copy(self)
                tentative.corr = self.corr.copy()
                Candidate.settle(tentative, x, y, stored, bias)
                self.first = tentative.code
            if np.any(value(x, self.first) != y):
                self.reset_at = self.n+len(y)
                # corr equals the signed evidence for every product. Reusing it with
                # a uniform prior exactly replays all paid training rows, billed once.
                self.log_prior = np.log(np.full(K, 1/K))
        super().settle(x, y, stored, bias)
        if self.n < 6:
            self.stop = False


class Supplement(Student):
    """Same E11 transaction, protection and purchase lottery in every arm."""

    def __init__(self, parent, arm: str):
        if arm not in ARMS:
            raise ValueError('Unknown supplementary arm')
        super().__init__(parent, {'bag': 'reset', 'cautious': 'qwen'}.get(arm, arm))
        self.arm = arm

    def offer(self, bits: np.ndarray, body: str, q, lottery: np.ndarray) -> tuple:
        a, ids = super().offer(bits, body, q, lottery)
        pair = self.pending[0]
        t = self.attempts[pair]
        # The first actions are always the native bias, before any feedback.
        if not t.j:
            if self.arm == 'bag':
                t.log_prior = np.log(bag_prior(self, pair))
            elif self.arm == 'cautious':
                self.attempts[pair] = Guard(t)
        return a, ids

    def feedback(self, correct: list[bool]) -> dict:
        t = self.attempts[self.pending[0]] if self.pending is not None else None
        row = super().feedback(correct)
        if isinstance(t, Guard):
            row.update(first=t.first, reset_at=t.reset_at)
        return row


def compare(actual, expected, where: str) -> None:
    """Require exact discrete replay and allow at most 1e-10 for BLAS scalars."""
    if isinstance(expected, dict):
        for k, v in expected.items():
            compare(actual[k], v, f'{where}/{k}')
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError('Length mismatch '+where)
        for i, v in enumerate(expected):
            compare(actual[i], v, f'{where}/{i}')
    elif isinstance(expected, float):
        if not abs(actual-expected) <= 1e-10:
            raise ValueError(f'Float mismatch {where} {actual} {expected}')
    elif actual != expected:
        raise ValueError(f'Mismatch {where} {actual} {expected}')


def warm(s: Supplement, orders: list, samples: dict, rules: list) -> tuple:
    traces = {i: [] for group in orders[:4] for i in group[0]}
    for group in orders[:4]:
        for j, wave in enumerate(group):
            for i in wave:
                traces[i].append(main.perform(s, samples[i, j], True))
    if s.pending or s.attempts or len(traces) != 37 or s.paid != sum(d['paid'] for d in s.ledger.values()):
        raise ArithmeticError('Unsettled old lessons')
    old = [t[-1]['decision'] for i, t in traces.items() if rules[i][2]]
    null = [t[-1]['decision'] for i, t in traces.items() if not rules[i][2]]
    if len(old) != 32 or len(null) != 5:
        raise ArithmeticError('Wrong mixture')
    return dict(paid=s.paid, monitor=37*8, accepted=len(s.codes),
                null_release=sum(bool(d['code']) for d in null),
                fallback=sum(bool(rows[-1].get('reset_at')) for rows in traces.values()),
                drift=max(d['drift'] for d in old+null)), traces


def probe(s: Supplement, i: int, samples: dict, handles: list, rule: tuple,
          process: np.ndarray, terminal: np.ndarray, exam: tuple, truth: np.ndarray) -> tuple:
    child = s.fork()
    seq = []
    for j in range(12):
        ep, bits, query, lottery, _, follow = samples[i, j]
        target = main.labels(ep.truth, rule, 0)
        seq.append(main.perform(child, (ep, bits, query, lottery, target, follow), True))
    item = main.grade(child, i, seq, process, terminal, handles)
    decision = seq[-1]['decision']
    if (s.paid+item['paid'] != child.paid or item['paid'] != sum(len(row['rows']) for row in seq)
            or not 10 <= item['paid'] <= 24 or any(len(r['rows']) != 2 for r in seq[8:])):
        raise ArithmeticError('Incorrect charge')
    for body, q in handles[i]:
        code = child.read(key(body), q)
        scores = main.sign(q.bias+value(exam[0], code))
        if code != item['code'] or float(np.mean(scores == truth[i])) != item['score']:
            raise ArithmeticError('Held wording changed endpoint')
    if s.bindings != {p: k for p, k in child.bindings.items() if p != main.PAIRS[i]}:
        raise ArithmeticError('Parent changed')
    item.update(path=[[r['n'], r['code']] for r in seq[:8]],
                false_release=item['published'] and not item['qualified'],
                unpublished=not item['published'], decision=decision,
                reset_at=seq[-1].get('reset_at', 0), first=seq[-1].get('first', seq[0]['code']))
    return item, seq


def study(seed: int) -> dict:
    """Recreate every prior student independently before opening original logs for checks."""
    event, forms = main.inputs()
    parent, boundary = main.predecessor(seed-2000, event)
    encoder = main.Encoder(parent, event)
    mapping, rules, groups, orders = main.curriculum(seed)
    queries = main.language.questions()
    handles = [[(main.language.bodies(f, *pair), q)
                for f, q in zip(main.language.FAMILIES, queries[pair])] for pair in main.PAIRS]
    samples, seen, _ = main.examples(seed, encoder, handles, rules, forms)
    audit, exam = (main.panel(seed, k, encoder) for k in (1, 2))
    boards = [tuple(sorted(b)) for b in seen+audit[2]+exam[2]]
    if len(set(boards)) != len(boards):
        raise ValueError('Overlapping layouts')
    permutation = cycle(seed)
    altered = rules.copy()
    for i in groups[-1]:
        altered[i] = change(rules[i], permutation)
    panels = {}
    for cond, curriculum in zip(CONDITIONS, (rules, altered)):
        process, _ = main.panel_scores(audit, curriculum, seed)
        terminal, y = main.panel_scores(exam, curriculum, seed)
        panels[cond] = (curriculum, process, terminal, y)
    logs, stable, results = {}, {}, {}
    sequential = {i: [] for i in groups[-1]}
    for arm in ARMS:
        s = Supplement(parent, arm)
        summary, logs[arm] = warm(s, orders, samples, rules)
        results[arm] = dict(warm=summary)
        for cond, (curriculum, process, terminal, y) in panels.items():
            items = []
            for i in groups[-1]:
                item, seq = probe(s, i, samples, handles, curriculum[i], process, terminal, exam, y)
                if cond == 'stable' and arm == 'reset':
                    stable[i] = seq
                items.append(item)
            results[arm][cond] = items
        if s.paid != summary['paid'] or len(s.ledger) != 37 or s.attempts or s.pending:
            raise ArithmeticError('Probe feedback leaked')
        if arm == 'reset':
            # Main reset had no independent forks. Replay its original shared
            # fifth batch separately, because earlier releases can change awake.
            replay = s.fork()
            for j, wave in enumerate(orders[-1]):
                for i in wave:
                    sequential[i].append(main.perform(replay, samples[i, j], True))
    # Original labels and branch logs are used only after all learning for this seed.
    raw = (main.DATA/f'stride_{seed}.json').read_bytes()
    ref = json.loads(raw)
    layout = main.digest(np.asarray(boards, dtype='<i8').tobytes())
    if (ref['root'] != boundary or ref['layout_digest'] != layout or ref['mapping'] != mapping
            or ref['groups'] != groups or ref['orders'] != orders or ref['rules'] != list(map(list, rules))):
        raise ArithmeticError('Original inputs differ')
    runs = {r['mode']: r for r in ref['runs']}
    changed_action = 0
    for arm in ARMS[:3]:
        lessons = {t['pair']: t for t in runs[arm]['lessons']}
        for i, seq in logs[arm].items():
            compare(seq, lessons[i]['trace'], f'{seed}/{arm}/{i}')
        if arm != 'reset':
            compare(results[arm]['stable'], runs[arm]['probes'][arm][-1], f'{seed}/{arm}/stable')
        else:
            for row, baseline in zip(results[arm]['stable'], runs['factor']['probes']['ablated'][-1]):
                i = row['pair']
                orig = lessons[i]
                compare(sequential[i], orig['trace'], f'{seed}/reset/sequential/{i}')
                changed_action += int(row['action'] != orig['action'])
                compare(row, {k: v for k, v in orig.items()
                              if k not in ('trace', 'stage', 'positive', 'action')},
                        f'{seed}/reset/{i}')
                compare(row['path'], baseline['path'], f'{seed}/ablated/{i}')
                for j, step in enumerate(stable[i]):
                    # The primary fifth batch has other siblings publishing in the
                    # background. Check the actual actions, verdicts and trajectory.
                    compare(step, {k: v for k, v in orig['trace'][j].items() if k != 'decision'},
                            f'{seed}/reset/{i}/{j}')
    print(seed, 'replayed', flush=True)
    return dict(seed=seed, cycle=permutation, held=groups[-1], original_log=main.digest(raw),
                layout=layout, parent=boundary, reset_changed_action=changed_action, results=results)


def summarize(students: list) -> dict:
    if [t['seed'] for t in students] != list(range(11301, 11333)):
        raise ValueError('Require every student in order')
    boot = np.random.default_rng(11381).integers(32, size=(10000, 32))

    def describe(values: np.ndarray) -> dict:
        mean = values.mean(0)
        lower, upper = np.quantile(values[boot].mean(1), [.025, .975], axis=0)
        return {k: [float(m), float(a), float(b)] for k, m, a, b in zip(FIELDS, mean, lower, upper)}

    matrices, arms, contrasts = {}, {}, {}
    for arm in ARMS:
        for cond in CONDITIONS:
            name = f'{arm}.{cond}'
            batches = [t['results'][arm][cond] for t in students]
            if any([r['pair'] for r in rows] != t['held'] or len(rows) != 8
                   for rows, t in zip(batches, students)):
                raise ValueError('Unpaired question')
            matrix = np.array([[[r[k] for k in FIELDS] for r in rows] for rows in batches], float)
            matrices[name] = matrix.mean(1)
            all_rows = sum(batches, [])
            arms[name] = dict(stats=describe(matrices[name]), paid=sum(r['paid'] for r in all_rows),
                              qualified=sum(r['qualified'] for r in all_rows),
                              wrong=sum(r['false_release'] for r in all_rows),
                              published=sum(r['published'] for r in all_rows),
                              fallback=sum(bool(r['reset_at']) for r in all_rows),
                              max_drift=max(r['decision']['drift'] for r in all_rows))
        delta = matrices[arm+'.shifted']-matrices[arm+'.stable']
        contrasts[arm+'.change'] = describe(delta)
        if arm != 'reset':
            contrasts[arm+'.change-reset'] = describe(delta-matrices['reset.shifted']+matrices['reset.stable'])
    for cond in CONDITIONS:
        for a, b in [(arm, 'reset') for arm in ARMS[1:]]+[('bag', 'qwen'), ('cautious', 'qwen')]:
            contrasts[f'{a}-{b}.{cond}'] = describe(matrices[f'{a}.{cond}']-matrices[f'{b}.{cond}'])
    warm_totals = {arm: {k: sum(t['results'][arm]['warm'][k] for t in students)
                         for k in ('paid', 'accepted', 'null_release', 'fallback')} for arm in ARMS}
    return dict(arms=arms, differences=contrasts, warm=warm_totals)


if __name__ == '__main__':
    lock = PLAN.read_bytes().split(b'<!-- end-methods -->')[0]+b'<!-- end-methods -->\n'
    if main.digest(lock) != LOCK:
        raise ValueError('Methods changed')
    if any(os.environ.get(k) != '1' for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS')):
        raise RuntimeError('Set BLAS and OpenMP thread counts to 1 before import')
    with ProcessPoolExecutor(max_workers=4) as workers:
        students = list(workers.map(study, range(11301, 11333)))
    if [s['original_log'] for s in students] != json.loads(
            (main.ROOT/'analysis/results/stride_summary.json').read_bytes())['logs']:
        raise ValueError('Original summary does not match replayed logs')
    report = dict(plan=LOCK, code=main.digest(Path(__file__).read_bytes()), bootstrap=[11381, 10000],
                  reproduction=dict(warm_windows=32*37*3*12, factor_qwen_forks=32*8*2,
                                    reset_final=32*8), students=students, summary=summarize(students))
    OUTPUT.write_text(json.dumps(report, separators=(',', ':'), allow_nan=False)+'\n')
    for arm, row in report['summary']['arms'].items():
        print(arm, row['paid'], row['qualified'], row['wrong'], row['fallback'])
