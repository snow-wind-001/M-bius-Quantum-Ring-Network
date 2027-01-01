"""Regrade E7 from saved action logs and independently regenerated prefix layouts.

Run from any directory. Five archived cohorts suffice. NumPy is used only for
the dispersed sampling PRNG. Check private source logs as well when available.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import random
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
FILES = ROOT / '.external'
OUTPUT = ROOT / 'analysis/results/compose_audit.json'
GROUPS = {
    'cross': (7301, 32, 'active matched dense_matched full local cheap reuse free dense plain reset'),
    'eight': (7401, 16, 'active matched dense_matched full local free'),
    'portable': (7501, 32, 'portable reference compact matched dense_matched full local cheap free reset'),
    'reserve': (7701, 32, 'reserve active local discount full reset'),
    'dispersed': (7801, 16, 'reserve local full'),
}
QUADRANTS = {(u, r): [p for p in range(100) if p not in (4, 95)
                      and (p >= 50, p % 10 >= 5) == (u, r)]
             for u, r in product((False, True), repeat=2)}
TOL = 1e-10


def check(ok: bool, *context) -> None:
    if not ok:
        raise ValueError(context)


def same(x: float, y: float) -> bool:
    return math.isclose(x, y, rel_tol=0, abs_tol=TOL)


def stream(seed: int, n: int, dispersed: bool = False) -> list:
    """Reproduce prefix PRNG alone. The two 128-case panels precede all lessons."""
    rng = random.Random(seed)
    used = set()
    windows = []
    for _ in range(16 + n*(4 if dispersed else 1)):
        histories = []
        for b, w in product((False, True), repeat=2):
            for _ in range(10000):
                spots = [rng.choice(QUADRANTS[u, d if u else not d])
                         for d in (b, w) for u in (True, False)]
                layout = tuple(sorted(spots))
                if len(set(layout)) == 4 and layout not in used:
                    used.add(layout)
                    break
            else:
                raise ValueError('No fresh layout')
            for i, j in product((0, 1), repeat=2):
                x, y = spots[i], spots[j+2]
                bits = tuple(1 if value else -1 for value in
                             (x >= 50, y >= 50, x % 10 >= 5, y % 10 >= 5))
                histories.append((layout, bits))
        rng.shuffle(histories)
        check(len({bits for _, bits in histories}) == 16, 'Incomplete four-bit window')
        windows.append(histories)
    if not dispersed:
        return [[bits for _, bits in window] for window in windows[16:]]

    # Match the choice/shuffle stream only. Layouts and orientation ordering
    # were independently reconstructed without loading the training framework.
    import numpy as np

    sampler = np.random.default_rng([seed, 781])
    result = []
    for j in range(16, len(windows), 4):
        selected = []
        for rows in windows[j:j+4]:
            for layout in sorted({layout for layout, _ in rows}):
                quartet = [bits for identity, bits in rows if identity == layout]
                check(len(quartet) == 4, 'Incomplete quartet')
                selected.append((layout, quartet[int(sampler.choice(4))]))
        sampler.shuffle(selected)
        check(len({layout for layout, _ in selected}) == 16, 'Repeated dispersed layout')
        result.append([bits for _, bits in selected])
    return result


def truth(bits: tuple, rule: int) -> int:
    """The signed target as a function of four bits, independent of the student."""
    a, b, c, d = bits
    return (*bits, *(-i for i in bits), a*b, c*d, -a*b, -c*d, a*d, c*b, -a*d, -c*b,
            min(a, d), min(c, b), max(a, d), max(c, b))[rule]


def plan_check(row: dict, group: str, seed: int) -> list:
    """Check schedule shape, families, axes and the closed-form eight-rule order."""
    plan = [(z['rule'], z['axis']) for z in row['lessons']]
    if group == 'eight':
        a = seed % 2
        b, j = 1-a, (seed//2) % 2
        expected = [(2*a, None), (2*a+1, None), (8+a+2*j, a), (2*b, None), (2*b+1, None),
                    (10+b-2*j, b), (10+a-2*j, a), (8+b+2*j, b)]
        check(plan == expected, 'Eight-stage schedule')
    else:
        check(sorted(plan[:4]) == [(i, None) for i in range(4)], 'Warmup')
        check(sorted(r for r, _ in plan[4:]) == list(range(8, 20)), 'Cross rules')
        for t, (rule, axis) in enumerate(plan[4:]):
            check((rule-8)//4 == (t+seed) % 3 and axis == (rule+seed//2) % 2, 'Axis')
    return plan


def audit_trace(t: dict, x: list, rule: int, axis: int | None) -> tuple:
    """Reconstruct rewards for every submitted action, including unpaid rows."""
    a, y, b, z = (t[k] for k in ('primary', 'bought', 'secondary', 'follow'))
    check(len(a) == len(y) == len(z) == 16 and set(a) <= {-1, 1}, 'Primary signs')
    target = [truth(u, rule) for u in x]
    ok = [s == v for s, v in zip(a, target)]
    check(all(p in (0, v) for p, v in zip(y, target)), 'Primary paid value')
    check(sum(ok) == t['correct'], 'Primary score')
    if len(set(target)) == 1:
        check(t['balanced'] is None, 'Single-class window cannot report balanced accuracy')
    else:
        acc = fmean(fmean(hit for hit, label in zip(ok, target) if label == sign)
                    for sign in (-1, 1))
        check(same(acc, t['balanced']), 'Primary balanced score')
    if axis is None:
        check(t['finished'] == 0 and b is None and t['branch'] is None and not any(z),
              'Single action')
    else:
        check(len(b) == 16 and set(b) <= {-1, 1} and t['finished'] == 16, 'Second signs')
        branch = [int(choice == -1) for choice in a]
        check(branch == t['branch'], 'Branch differs from commitment')
        follow = [u[2*axis+k] for u, k in zip(x, branch)]
        check(all(p in (0, v) for p, v in zip(z, follow)), 'Follow paid value')
        ok2 = [s == v for s, v in zip(b, follow)]
        check(sum(ok2) == t['correct2'] and sum(i and j for i, j in zip(ok, ok2)) == t['both'],
              'Follow and joint scores')
    counts = (16-y.count(0), 16-z.count(0))
    check(sum(counts) == t['paid'] and counts[0] > 0, 'Window charge')
    return counts, sum(p == s for p, s in zip(y, a))


def audit_lesson(z: dict, xs: list, reference: dict, mode: str, group: str,
                 atoms: int, slots: int, counts: Counter) -> tuple:
    """Check action commitments against candidate windows and prequential evidence."""
    rule, axis = z['rule'], z['axis']
    d = z['decision']
    op, w = d['operation'], d['windows']
    check(len(xs) == len(z['trace']) == d['attempts'] == len(w), 'Window count')
    check(len(z['curve']) == len(xs)+1 and all(0 <= s <= 1 for s in z['curve']), 'Curve')
    n = follow = changes = known_dense = known_hits = 0
    hit = 0 if z['curve'][0] >= .80 else None
    for j, (t, bits, h, ref) in enumerate(zip(z['trace'], xs, w, reference['trace'])):
        (m, f), correct = audit_trace(t, bits, rule, axis)
        if t['balanced'] is None:
            check(group == 'dispersed', 'Single-class window in a complete quartet stream')
            counts['single_class_windows'] += 1
        if (group in ('reserve', 'dispersed') and mode in ('reserve', 'discount', 'reset')
                and h['program'] is not None and (changes or any(
                    r['program'] and r['correct'] < r['n'] for r in w[:j]))):
            check(m == 16, 'Visible conflict did not restore full primary verification')
            counts['observable_conflict_windows'] += 1
        counts['windows'] += 1
        counts['primary_actions'] += 16
        counts['follow_actions'] += t['finished']
        counts['paid_primary'] += m
        counts['paid_follow'] += f
        if mode in ('matched', 'dense_matched'):
            check((m, f) == (16-ref['bought'].count(0), 16-ref['follow'].count(0)),
                  'Unmatched counts', j)
            counts['paired_windows'] += 1
            equal = t['bought'] == ref['bought']
            counts['paired_primary_identical'] += int(equal)
            if mode == 'dense_matched':
                check(equal, 'Dense matched mask')
            if axis is not None:
                counts['paired_follow_branch_differences'] += sum(
                    a != b for a, b in zip(t['branch'], ref['branch']))
        if mode in ('full', 'dense', 'plain') or (group != 'eight' and axis is None):
            check(m == 16 and f == t['finished'], 'Full-budget condition')
        check(h['n'] == m and h['correct'] == correct, 'Paid primary score', j)
        check(h['old'] == (w[j-1]['next'] if j else None), 'Shadow continuity')
        check(h['directions'] == (0 if mode == 'plain' else atoms), 'Direction count')
        check(math.isfinite(h['dense_step']) and h['dense_step'] >= 0, 'Shadow step')
        check(h['next'] in ('dense', 'linear', 'table'), 'Unknown candidate')
        p = h['program']
        check((p is not None) == (h['old'] == 'table'), 'Invalid table witness')
        if p is not None:
            check(0 <= p[0] < p[1] < atoms and 0 <= p[2] < 16, 'Table outside basis')
        if h['old'] == 'dense':
            known_dense += m
            known_hits += correct
        after = w[j+1]['program'] if j+1 < len(w) else d['rule']
        changes += int(j > 0 and (h['old'], p) != (h['next'], after))
        n += m
        follow += f
        if hit is None and z['curve'][j+1] >= .80:
            hit = n+follow
    if group == 'dispersed' and axis is not None:
        target = [truth(bits, rule) for batch in xs for bits in batch]
        actions = [s for t in z['trace'] for s in t['primary']]
        check(len(set(target)) == 2 and len(target) == 64, 'Incomplete pooled targets')
        pooled = fmean(sum(a == y == label for a, y in zip(actions, target))/target.count(label)
                       for label in (-1, 1))
        check(same(z['pooled_balanced'], pooled), 'Pooled class score')
        counts['pooled_lessons'] += 1
    check(z['primary'] == d['labels'] == n and z['paid'] == n+follow, 'Lesson charges')
    check(z['hit'] == hit and d['shadow_changes'] == changes, 'Hit or candidate changes')
    evidence = [r for r in w if d['rule'] is not None and r['program'] == d['rule']]
    tested = sum(h['n'] for h in evidence)
    hits = sum(h['correct'] for h in evidence)
    check(tested == d['pretest'] and hits == d['hits'], 'Pretest receipt')
    check((d['rule'] is not None) == (w[-1]['next'] == 'table'), 'Final candidate')
    check(op in ('reuse', 'freeze', w[-1]['next']), 'Settlement kind')
    check(same(d['fit']*n, round(d['fit']*n)) and 0 <= d['fit'] <= 1, 'Fit granularity')
    check(math.isfinite(d['step']) and d['step'] >= 0, 'Deployment step')
    if op in ('freeze', 'reuse'):
        check(d['step'] == 0, 'Unexpected weight change')
    if op == 'freeze':
        check(d['floor'] is None, 'Freeze receipt')
        counts['freeze_below_fit'] += int(d['fit'] < .8)
        counts['freeze_insufficient_table_test'] += int(
            d['rule'] is not None and (tested < 8 or hits < .80*tested))
        counts['hit_without_release'] += int(hit is not None)
    else:
        if op != 'reuse':
            check(d['fit'] >= .8, 'Published despite insufficient fit')
        if op == 'table':
            check(tested >= 8 and hits >= .8*tested, 'Unverified table published')
            counts['published_table_trials'] += tested
            counts['published_table_hits'] += hits
        if d['floor'] is not None:
            check(math.isfinite(d['floor']) and (mode == 'free' or d['floor'] >= -1e-8),
                  'Anchor floor violated')
            counts['negative_floors'] += int(d['floor'] < -1e-8)
        else:
            check(slots == 0, 'Missing floor after publication')
        if op != 'reuse' and not same(z['post'], z['curve'][-1]):
            counts['published_score_changed'] += 1
            counts['published_score_fell'] += int(z['post'] < z['curve'][-1])
    if d.get('portable_dense'):
        check(group in ('portable', 'reserve', 'dispersed')
              and mode not in ('reference', 'compact') and op == 'dense'
              and atoms < 6, 'Improper dense eligibility')
        trials, hd = d['dense_pre_trials'], d['dense_pre_hits']
        check(trials == n-w[0]['n'] and trials >= 16 and .85*trials <= hd <= trials,
              'Dense threshold')
        check(known_hits <= hd <= known_hits+trials-known_dense, 'Dense observed predictions')
        counts['portable_dense'] += 1
        counts['dense_trials_not_individually_logged'] += trials-known_dense
    if mode in ('dense', 'plain', 'dense_matched'):
        check(all(h['next'] != 'table' for h in w), 'Table in disabled control')
    counts['op_'+op] += 1
    counts['lessons'] += 1
    counts['hit_with_post_below_threshold'] += int(hit is not None and z['post'] < .80)
    return (min(6, atoms+int(op == 'linear' or d.get('portable_dense', False))),
            slots+int(op not in ('freeze', 'reuse')))


def metrics(row: dict, slots: int, atoms: int) -> dict:
    """Recompute every reported per-seed metric from lower-level fields."""
    lessons, end, tracks, cost = (row[k] for k in ('lessons', 'end', 'tracks', 'cost'))
    old = [i for i, z in enumerate(lessons) if z['axis'] is None]
    new = [i for i in range(len(lessons)) if i not in old]
    rows = [lessons[i] for i in new]
    logs = [t for z in rows for t in z['trace']]
    check(len(lessons) == len(end) == len(tracks), 'Offline dimensions')
    for i, z in enumerate(lessons):
        check(len(tracks[i]) == len(lessons)-i and same(z['post'], tracks[i][0]), 'Track')
        check(len(end[i]) == 8 and all(0 <= v <= 1 for v in tracks[i]), 'End')
        for acc, bac, route in end[i]:
            check(0 <= acc <= 1 and 0 <= bac <= 1 and -1 <= route < slots, 'Endpoint')
            size = 32 if z['rule'] >= 16 else 64
            # Feasible numbers of correct majority and minority predictions.
            h = round(128*acc)
            check(same(h, 128*acc) and any(0 <= h-j <= 128-size and
                  same(.5*(j/size+(h-j)/(128-size)), bac) for j in range(size+1)),
                  'Endpoint histogram infeasible')
    loss = [t[0]-min(t) for t in tracks]
    baseline = max(loss[i] for i in old)
    total = sum(z['paid'] for z in lessons)
    secondary = sum(t['paid'] - (16-t['bought'].count(0)) for t in logs)
    check(cost['primary'] == total-secondary and cost['follow'] == secondary, 'Cost ledger')
    check(cost['slots'] == slots and cost['atoms'] == atoms and cost['weights'] == (slots+1)*1089
          and cost['weight_bytes'] == 8*cost['weights'] and cost['state_bytes'] == 512
          and cost['context_bytes'] == slots*(slots+1)*8, 'State size')
    frozen = sum(z['decision']['operation'] == 'freeze' for z in lessons)
    joint = (not frozen and baseline <= .05 and min(min(tracks[i]) for i in old) >= .8
             and all(r[0][1] >= .8 for r in end))
    def mean_end(ids: list, forms: tuple) -> float:
        return fmean(end[i][f][1] for i in ids for f in forms)
    result = dict(total=total, new=sum(z['paid'] for z in rows),
                  primary=sum(z['primary'] for z in rows), follow=secondary,
                  first=fmean(t['correct'] for t in logs)/16,
                  balanced=(fmean(z['pooled_balanced'] for z in rows) if 'pooled_balanced' in rows[0]
                            else fmean(t['balanced'] for t in logs)),
                  both=fmean(t['both'] for t in logs)/16,
                  follow_accuracy=fmean(t['correct2'] for t in logs)/16,
                  end=mean_end(new, (0,)), old=mean_end(old, (0,)), old_loss=baseline,
                  loss=max(loss), joint=int(joint), held=int(joint and max(loss) <= .05
                      and min(map(min, tracks)) >= .8),
                  reached=fmean(z['hit'] is not None for z in rows),
                  wait=fmean(z['hit'] if z['hit'] is not None else 128 for z in rows),
                  tables=sum(z['decision']['operation'] == 'table' for z in rows),
                  freezes=frozen, changes=sum(z['decision']['shadow_changes'] for z in rows),
                  length=sum(z['decision']['step'] for z in lessons),
                  complete=sum(t['finished'] for t in logs), trained=mean_end(new, (1, 2)),
                  words=mean_end(new, (3, 4)), coordinates=mean_end(new, (5,)),
                  fresh=mean_end(new, (6, 7)),
                  strict=int(joint and all(c[1] >= .8 for r in end for c in r)))
    check(result.keys() == row['metrics'].keys(), 'Metric keys')
    for k, value in result.items():
        check(same(value, row['metrics'][k]), 'Metric mismatch', k, value, row['metrics'][k])
    return result


def audit_group(group: str, start: int, n: int, order: str) -> dict:
    """Join matched arms by seed, lesson, window and branch-aware payment type."""
    modes = order.split()
    totals = {m: Counter() for m in modes}
    per_seed = {m: [] for m in modes}
    hashes = {}
    archive = OUTPUT.with_name(f'compose_{group}.json.gz').read_bytes()
    summary = json.loads(OUTPUT.with_name('compose_summary.json').read_text())[group]
    check(summary['digest'] == hashlib.sha256(archive).hexdigest(), 'Archive digest', group)
    rows = json.loads(gzip.decompress(archive))
    check(len(rows) == n and summary['seeds'] == list(range(start, start+n))
          and summary['main'] == modes[0], 'Archived cohort')
    transfer = []
    for seed, arms in enumerate(rows, start=start):
        path = FILES / f'compose_main_{group}_{seed}.json'
        if path.exists():
            raw = path.read_bytes()
            hashes[path.name] = hashlib.sha256(raw).hexdigest()
            check(json.loads(raw) == arms, 'Source and archive disagree', seed)
        check([r['mode'] for r in arms] == modes, 'Arms', seed)
        plan = plan_check(arms[0], group, seed)
        windows = stream(seed, 48 if group == 'eight' else 80, group == 'dispersed')
        for row in arms:
            mode = row['mode']
            check(row['seed'] == seed and plan_check(row, group, seed) == plan, 'Pairing', seed)
            atoms = slots = cursor = 0
            baseline = None
            for i, (z, ref) in enumerate(zip(row['lessons'], arms[0]['lessons'])):
                if mode == 'reset' and i >= 4:
                    if baseline is None:
                        baseline = atoms, slots
                    atoms, slots = baseline
                width = 8 if z['axis'] is None else 4
                try:
                    atoms, slots = audit_lesson(z, windows[cursor:cursor+width], ref, mode,
                                                group, atoms, slots, totals[mode])
                except ValueError as exc:
                    raise ValueError((group, seed, mode, i)) from exc
                cursor += width
            check(cursor == len(windows), 'Incomplete run')
            if mode != 'reset':
                per_seed[mode].append(metrics(row, slots, atoms))
            else:
                new = row['lessons'][4:]
                check(all(0 <= z['fresh_end'] <= 1 for z in new), 'Reset terminal')
                per_seed[mode].append(dict(
                    end=fmean(z['fresh_end'] for z in new),
                    new=sum(z['paid'] for z in new),
                    primary=sum(z['primary'] for z in new),
                    both=fmean(t['both']/16 for z in new for t in z['trace']),
                    reached=fmean(z['hit'] is not None for z in new),
                    wait=fmean(z['hit'] if z['hit'] is not None else 128 for z in new)))
                transfer.extend((b['hit']-a['hit'])/b['hit'] for a, b in
                                zip(arms[0]['lessons'][4:], new) if b['hit'] and a['hit'] is not None)
    means = {mode: {k: fmean(r[k] for r in rows) for k in rows[0]}
             for mode, rows in per_seed.items()}
    contrasts = 0
    for m, values in means.items():
        for key, value in values.items():
            check(same(value, summary['means'][m][key]), 'Mean mismatch', group, m, key)
            if m != modes[0]:
                est = summary['main_minus'][m][key][0]
                check(same(est, means[modes[0]][key]-value), 'Paired difference')
                contrasts += 1
    if 'reset' in modes:
        check(len(transfer) == summary['defined_pairs']
              and same(fmean(transfer), summary['conditional_transfer']), 'Conditional transfer')
    return dict(files=hashes, seeds=n, modes=modes, counts=totals, means=means,
                checked_contrasts=contrasts, checked_means=sum(map(len, means.values())),
                archive_sha256=summary['digest'], checked_source_files=len(hashes))


def main() -> None:
    groups = {k: audit_group(k, *args) for k, args in GROUPS.items()}
    totals = sum((c for g in groups.values() for c in g['counts'].values()), Counter())
    result = dict(
        status='passed', tolerance=TOL, totals=totals,
        scope=[
            'Each logged primary and follow action, signed purchased value and charge regraded '
            'against a separately generated seeded four-move prefix. All unpurchased rows included.',
            'Matched primary and follow counts by window. Dense-matched additionally uses the '
            'same primary rows. Follow masks and realized replies need not coincide.',
            'Program identity across windows, paid pretest counts, publication requirements, '
            'reported margin floors, tracked losses and metrics recomputed from saved fields.',
            'Dispersed rows selected by layout from the regenerated windows. Single-class '
            'windows require a null balanced score. Pool all 64 decisions per new lesson '
            'before averaging its two class recalls and taking the macro mean across lessons.',
            'Reset means describe independent restarts after four lessons. No shared terminal '
            'student or joint retention metric. All waits substitute 128 for a miss.',
        ],
        limitations=[
            'No model execution, timestamps, logits, RNG schedule replay for the order of rules '
            'within families, physical suffix or Go move legality replay. Logs cannot prove '
            'chronology, absence of leakage, independent test use or action provenance.',
            'Terminal and process scores checked for bounds, terminal feasibility and consistent '
            'aggregation only. No rowwise predictions are logged on these panels.',
            'Fit, floor, reuse, route binding, credit policy and hidden alternate dense predictions '
            'cannot be independently reconstructed from receipts. Rejecting a candidate does '
            'not imply its temporary shadow never passed the process threshold.',
            'A held-out action span may change under publication. The prequential table evidence '
            'is for the candidate on its paid support, not an independent test of the deployed model.',
            'Core metric means and paired point estimates verified. Bootstrap limits, auxiliary '
            'studies, early/late contrasts, runtime and exact memory allocation not reproduced.',
        ], groups=groups)
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+'\n')
    print(dict(totals))


if __name__ == '__main__':
    main()
