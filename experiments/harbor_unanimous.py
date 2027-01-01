"""Paired E13 transfer to a withheld symmetric table, with unshared probe updates."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from math import ceil

import numpy as np

from experiments import harbor_online as m
from experiments.stride_arena import _prefix, draw
from mqr.studies.harbor_checkpoint import load
from mqr.studies.harbor_rule import rotation
from mqr.studies.harbor_student import verify
from mqr.studies.harbor_turn import Adaptive

SEEDS = range(15302, 15333)
ARMS = {'before':(True, True), 'after':(True, True),
        'no_law':(True, False), 'reset':(False, False)}
PLAN = m.ROOT/'analysis/harbor_unanimous_plan.md'


def course(seed: int) -> tuple[list, list]:
    """Reuse the 16 names only. The evaluator generates fresh signs and lesson order."""
    if seed not in SEEDS:
        raise ValueError('Development or unknown student')
    rng = np.random.default_rng([seed, 66013])
    ids = rng.permutation(m.course(seed)[0][64:]).tolist()
    refs = m.curriculum(seed-4000)[0]
    rules = [(*(refs[k] for k in m.TRIPLES[i]), int(rng.choice([-1, 1]))) for i in ids]
    return ids, rules


def counts(truth: np.ndarray, rule: tuple) -> np.ndarray:
    """Physical first-black votes from game histories, independent of learned atom indices."""
    return (truth[:, :, :2].reshape(-1, 10)[:, list(rule[:3])] > 0).sum(1)


def labels(truth: np.ndarray, rule: tuple) -> np.ndarray:
    k = counts(truth, rule)
    return rule[3]*np.where((k == 0) | (k == 3), 1, -1)


def material(seed: int, parent, forms: list, event: np.ndarray, rules: list) -> tuple:
    """Rebuild all training, process, exam and legacy panels without using earlier layouts."""
    base = 660000000+10000*(seed-15301)
    offsets = [((seed-4000)*10000, 45), (350000000+(seed-15301)*10000, 80),
               (540000000+(seed-15301)*10000, 80)]
    old_keys = {tuple(sorted(_prefix(origin+i)[0])) for origin, n in offsets for i in range(12*n)}
    layouts = set()
    encoder = m.GuardedEncoder(parent.parent.parent, event)

    def arena(j: int, delay: int):
        board = draw(base+j, delay)
        key = tuple(sorted(board.moves[0, :20].tolist()))
        if key in old_keys or key in layouts:
            raise ArithmeticError('Repeated layout')
        layouts.add(key)
        return board

    proof = encoder.verify(*[[arena(7000+20*j+i, 16*j).moves for i in range(4)] for j in range(2)])
    if not proof['folded']:
        raise ArithmeticError('State fold')
    lessons = []
    for t, rule in enumerate(rules):
        windows = []
        for j in range(12):
            ep = arena(12*t+j, 2*(j % 6))
            frame = encoder.encode(ep.moves)
            draw_ids = np.sort(np.random.default_rng([seed, 66014, t, j]).choice(32, 2, replace=False))
            branch = (t+j+seed) % 2
            follow = np.stack([m.sign(encoder.old.book.score(frame.base, forms[0][2*branch+h]))
                               for h in (0,1)], axis=1)
            windows.append((ep, frame.bits, draw_ids, labels(ep.truth, rule), follow))
        lessons.append(windows)

    def panel(start: int, n: int) -> tuple:
        seen, bits, raw = set(), [], []
        for j in range(1800):
            ep = arena(start+j, 12+2*(j % 7))
            parity = tuple(ep.truth[0, :, 0] == ep.truth[0, :, 1])
            if parity in seen or (n == 16 and sum(parity) % 2):
                continue
            seen.add(parity)
            bits.append(encoder.encode(ep.moves).bits)
            raw.append(ep.truth)
            if len(seen) == n:
                truth = np.vstack(raw)
                return (np.vstack(bits), np.stack([labels(truth, r) for r in rules])), truth
        raise ArithmeticError('Incomplete evaluation panel')

    process, _ = panel(2000, 16)
    exam, truth = panel(4000, 32)
    old = encoder.encode(np.vstack([arena(7800+j, 24).moves for j in range(2)]))
    fingerprint = m.digest(np.array(sorted(layouts), dtype='<i8').tobytes())
    return lessons, process, exam, truth, old, fingerprint


def measure(student: Adaptive, t: int, ctx: tuple, k: np.ndarray) -> dict:
    """Evaluate the paid probe once. Keep the 12-window receipt and all failed outcomes."""
    row = m.run(student, t, ctx)
    verify(student)
    exam, ids, prompts = ctx[2], ctx[3], ctx[5]
    code = row['trace'][-1]['decision']['code']
    raw = rotation(exam[0], code)
    y = exam[1][t]
    cells, balanced = [], []
    for _, q in prompts[m.TRIPLES[ids[t]]][:2]:
        hit = m.sign(q.bias+raw) == y
        cells.append([float(hit[k == j].mean()) for j in range(4)])
        balanced.append(float(np.mean([hit[y == j].mean() for j in (-1,1)])))
    row.update(cells=cells, balanced=min(balanced), min_cell=float(np.min(cells)),
               cap18=row['n80'] or 18)
    if row['paid'] != sum(len(w['verdict']) for w in row['trace']):
        raise ArithmeticError('Feedback mismatch')
    return row


def branch(start: Adaptive, arm: str) -> Adaptive:
    """Only the prior switches differ. The query ledger and protected state are inherited."""
    child = start.fork()
    child.context.use = list(ARMS[arm])
    return child


def study(seed: int) -> dict:
    event, forms = m.inputs()
    parent, root = m.ancestor(seed, event)
    blob = (m.DATA/f'harbor_{seed}_64.e13').read_bytes()
    s, _ = load(blob, parent, root)
    ids, rules = course(seed)
    if (s.route != 'quarter' or s.context.mode != 'early' or len(s.ledger) != 64
            or any(m.TRIPLES[i] in s.ledger for i in ids)):
        raise ArithmeticError('Wrong prefix or known question')
    prompts, vocab = m.harbor_prompt.bank()
    training, proc, exam, truth, old, layouts = material(seed, parent, forms, event, rules)
    base = parent.parent.parent.source.book.base
    cols = []
    for j in (0, 2):
        pos, exact = base.retrieve(forms[0][j])
        if not exact:
            raise ArithmeticError('Missing old atom')
        cols.append(base.atoms.index(pos))
    programs = []
    for a,b,c,pol in rules:
        triple = sorted(4*(x//2)+cols[x % 2] for x in (a,b,c))
        i, = np.flatnonzero((m.TRI == triple).all(1))
        programs.append(int((7*i+2)*pol))
    ctx = training, proc, exam, ids, programs, prompts, vocab
    cells = [counts(truth, r) for r in rules]
    if any(np.bincount(k).tolist() != [128,384,384,128] for k in cells):
        raise ArithmeticError('Wrong physical frequencies')
    bank = m.legacy(parent)+[entry for key in s.ledger for entry in prompts[key]]
    before = m.old_scores(s, old, bank)
    experienced = s.fork()
    train = [measure(experienced, t, ctx, cells[t]) for t in range(8)]
    checks, changed = before.size, int(np.count_nonzero(m.old_scores(experienced, old, bank) != before))
    learned = [entry for i in ids[:8] for entry in prompts[m.TRIPLES[i]]]
    acquired = m.old_scores(experienced, old, learned)
    probes = {}
    for arm in ARMS:
        start = s if arm == 'before' else experienced
        rows = []
        for t in range(8, 16):
            child = branch(start, arm)
            row = measure(child, t, ctx, cells[t])
            if child.paid-start.paid != row['paid'] or len(child.ledger) != len(start.ledger)+1:
                raise ArithmeticError('Branch contamination')
            rows.append(row)
            changed += int(np.count_nonzero(m.old_scores(child, old, bank) != before))
            checks += before.size
            if arm != 'before':
                changed += int(np.count_nonzero(m.old_scores(child, old, learned) != acquired))
                checks += acquired.size
        probes[arm] = rows
    out = dict(seed=seed, archive=m.digest(blob), layouts=layouts, ids=ids, rules=rules,
               expected=programs, train=train, **probes, checks=checks, changed=changed)
    print(seed, changed, [sum(r['paid'] for r in out[k]) for k in ('train', *ARMS)], flush=True)
    return out


FIELDS = ('reached', 'capped', 'cap18', 'teach', 'monitor', 'paid', 'qualified', 'cost',
          'wrong', 'released', 'identified', 'signed_wrong', 'score', 'balanced', 'min_cell',
          'online', 'after2', 'after4', 'native_ok')


def summarize(students: list[dict]) -> dict:
    """Paired resampling of complete students. Neither tasks nor windows are IID replicates."""
    rng = np.random.default_rng(66137)
    sample = rng.integers(len(students), size=(10000, len(students)))
    means, comparisons, arrays = {}, {}, {}
    for arm in ('train', *ARMS):
        data = [[r for r in x[arm]] for x in students]
        arrays[arm] = np.array([[[r[f] for f in FIELDS] for r in rows] for rows in data], float)
        avg = arrays[arm].mean((0, 1))
        means[arm] = dict(zip(FIELDS, avg.tolist()))
        means[arm]['hits'] = [sum((r['n80'] or 18) <= k for rows in data for r in rows)
                              for k in range(2,17,2)]
        means[arm]['sums'] = {f:sum(int(r[f]) for rows in data for r in rows)
                              for f in ('paid','teach','monitor','wrong','reached','qualified','released')}
    for arm in ('before', 'no_law', 'reset'):
        delta = (arrays['after']-arrays[arm]).mean(axis=1)
        lo, hi = np.quantile(delta[sample].mean(axis=1), [.025, .975], axis=0)
        estimates = {k:[float(a),float(b),float(c)] for k,a,b,c in zip(FIELDS,delta.mean(0),lo,hi)}
        pairs = [(a['n80'], b['n80']) for x in students for a,b in zip(x[arm], x['after'], strict=True)]
        gain = [(a-b)/a for a,b in pairs if a and b]
        estimates['paired'] = dict(both=len(gain), gain_mean=float(np.mean(gain)) if gain else None,
            only_after=sum(not a and bool(b) for a,b in pairs),
            only_control=sum(bool(a) and not b for a,b in pairs),
            neither=sum(not a and not b for a,b in pairs))
        comparisons['after_minus_'+arm] = estimates
    saved = means['before']['paid']-means['after']['paid']
    return dict(means=means, comparisons=comparisons, students=len(students),
                extrapolated_queries=ceil(8*means['train']['paid']/saved) if saved > 0 else None,
                changed=sum(x['changed'] for x in students), checks=sum(x['checks'] for x in students))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=5, choices=range(1, 6))
    args = parser.parse_args()
    plan = m.digest(PLAN.read_bytes())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        students = list(pool.map(study, SEEDS))
    out = dict(plan=plan, summary=summarize(students), runs=students)
    path = m.ROOT/'analysis/results/harbor_unanimous.json'
    path.write_text(json.dumps(out, separators=(',', ':'), allow_nan=False)+'\n', encoding='utf-8')
    print(out['summary']['means'])


if __name__ == '__main__':
    main()
