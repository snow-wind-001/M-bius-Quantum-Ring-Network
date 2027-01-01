"""Independent offline E8 receipt regrade. Uses no model, runner or summary functions."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import random
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from statistics import fmean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis/results'
MODES = ('factor', 'flat', 'frequency', 'shuffled', 'nearest', 'reset')
NAMES = 'TPHGV'
OPS = (9, 6, 8, 14)
PAIRS = tuple(combinations(range(4), 2))
QUADRANTS = {(u, r): [p for p in range(100) if p not in (4, 95)
                      and (p >= 50, p % 10 >= 5) == (u, r)]
             for u, r in product((False, True), repeat=2)}


def check(ok: bool, *message) -> None:
    if not ok:
        raise ValueError(message)


def library() -> list:
    """Recompute dictionary order by complete truth-vector equivalence."""
    labels = {}
    for i, j in PAIRS:
        for code in range(16):
            y = tuple((code >> (2*x[i]+x[j])) & 1 for x in product((0, 1), repeat=4))
            labels.setdefault(y, (i, j, code))
    check(len(labels) == 70, 'Dictionary')
    return list(labels.values())


PROGRAMS = library()


def schedule(seed: int) -> tuple:
    """Independently draw the atom order, 5 balanced rounds and 4 excluded tasks."""
    rng = np.random.default_rng([seed, 801])
    atoms = rng.permutation(4).tolist()
    pairs = [rng.permutation(6).tolist() for _ in OPS]
    hidden = [(*PAIRS[p.pop()], op) for p, op in zip(pairs, OPS)]
    order = [(*PAIRS[pairs[k][round_]], OPS[k]) for round_ in range(5) for k in rng.permutation(4)]
    check(len(set(order+hidden)) == 24, 'Exposure overlap')
    return atoms, order, hidden


def bits(row: list) -> tuple:
    a, b = row[:2]
    return (int(a >= 50), int(b >= 50), int(a % 10 >= 5), int(b % 10 >= 5))


def course(obj: dict, atoms: list, counts: Counter) -> list:
    """Recreate all first four placements, including omitted base training prefixes."""
    rng = random.Random(obj['seed'])
    used = set()
    def draw():
        rows = []
        for black, white in product((0, 1), repeat=2):
            while True:
                a, b, c, d = [rng.choice(QUADRANTS[up, orient if up else 1-orient])
                              for orient in (black, white) for up in (1, 0)]
                key = tuple(sorted((a, b, c, d)))
                if len(set(key)) == 4 and key not in used:
                    used.add(key)
                    break
            rows.extend([[x, y, other_x, other_y] for x, other_x in ((a, b), (b, a))
                         for y, other_y in ((c, d), (d, c))])
        rng.shuffle(rows)
        check(len(set(map(bits, rows))) == 16, 'Incomplete sign cube')
        return rows
    panels = [[m for _ in range(8) for m in draw()] for _ in range(2)]
    check(obj['actions'] == panels, 'Held panel identity')
    check([p['rule'] for p in obj['prefix']] == atoms, 'Atom order')
    for z in obj['prefix']:
        d = z['decision']
        check(len(z['trace']) == len(d['windows']) == d['attempts'] == 8
              and d['labels'] == 128, 'Base schedule')
        check(d['operation'] == 'linear' or (d['operation'] == 'dense' and d['portable_dense']),
              'Missing learned atom')
        for t, w in zip(z['trace'], d['windows']):
            y = [2*bits(x)[z['rule']]-1 for x in draw()]
            check(t['y'] == y and w['n'] == len(t['a']) == 16 and set(t['a']) <= {-1, 1}
                  and w['correct'] == sum(u == v for u, v in zip(t['a'], y)), 'Base payment')
            counts['base_paid_once_per_seed'] += 16
    cost = obj['base_cost']
    check((cost['primary'], cost['follow'], cost['atoms'], obj['gate']) == (512, 0, 4, 4),
          'Base counters')
    batches = [[draw() for _ in range(4)] for _ in range(20)]
    check(batches == obj['prefixes'] and len(used) == 512, 'Training/held prefix layouts')
    counts['distinct_layouts_within_seed'] += len(used)
    return [[list(map(bits, w)) for w in unit] for unit in batches]


def teacher(x: tuple, spec: tuple) -> tuple:
    """Evaluate the four operators by meaning, independently of truth-mask encoding."""
    i, j, op = spec
    a, b = x[i], x[j]
    yes = {9: a == b, 6: a != b, 8: a and b, 14: a or b}[op]
    return 2*a+b, 2*int(yes)-1


def rubric(panel: list, spec: tuple) -> tuple:
    """Masks for independently grading all packed 128-action cell counts."""
    masks = [0]*4
    yes = 0
    for idx, item in enumerate(panel):
        cell, answer = teacher(bits(item), spec)
        bit = 1 << (127-idx)
        masks[cell] |= bit
        if answer > 0:
            yes |= bit
    check(all(m.bit_count() == 32 for m in masks), 'Unbalanced cell panel')
    return masks, yes


def grade(s: dict, key: tuple, counts: Counter) -> None:
    masks, y = key
    actions = bytes.fromhex(s['actions'])
    check(len(actions) == 16, 'Packed panel length')
    errors = y ^ int.from_bytes(actions, 'big')
    cells = [32-(mask & errors).bit_count() for mask in masks]
    fn = (y & errors).bit_count()
    ba = 1-.5*(fn/y.bit_count()+(errors.bit_count()-fn)/(128-y.bit_count()))
    check(s['cells'] == cells and math.isclose(s['ba'], ba, abs_tol=1e-12, rel_tol=0)
          and s['pass90'] is (ba >= .90 and min(cells) >= 26), 'Packed panel scores')
    counts['graded_panels'] += 1


def online(z: dict, batches: list, l: int, seed: int, counts: Counter) -> list:
    """Reconstruct every paid outcome and both realized actions before looking at curves."""
    traces = z['trace']
    check(len(traces) == 4, 'Missing teaching window')
    fees = [0]
    for j, (t, window) in enumerate(zip(traces, batches)):
        a, b, labels = t['a'], t['b'], t['labels']
        check(len(a) == len(b) == len(labels) == t['done'] == 16 and
              set(a+b) <= {-1, 1}, 'Unfinished action')
        axis = (seed+l+j) % 2
        branch = [int(choice == -1) for choice in a]
        check(t['axis'] == axis and t['branch'] == branch, 'Branch')
        y = [teacher(x, z['task'])[1] for x in window]
        follow = [2*x[2*axis+k]-1 for x, k in zip(window, branch)]
        main = [u == v for u, v in zip(y, a)]
        other = [u == v for u, v in zip(follow, b)]
        check((sum(main), sum(other), sum(x and v for x, v in zip(main, other))) ==
              (t['first'], t['second'], t['both']), 'Incorrect action score')
        mask = [p != 0 for p in labels]
        n = sum(mask)
        check(all(p in (0, target) for p, target in zip(labels, y))
              and n == t['n'] and t['hits'] == sum(p == v for p, v in zip(a, labels)),
              'Paid labels')
        check(0 <= t['next'] < 70 and 1 <= t['ties'] <= 70 and
              (t['prior'] is None or 0 <= t['prior'] < 70), 'Candidate range')
        if j:
            prev = traces[j-1]
            check(t['prior'] == prev['next'], 'Prepayment candidate mismatch')
            if not n or j == 3:
                check(all(t[k] == prev[k] for k in ('next', 'ties', 'errors')),
                      'Changed candidate without identification data')
            else:
                check(prev['errors'] <= t['errors'] <= prev['errors']+n-t['hits'],
                      'Best cumulative loss infeasible')
        if j == 0:
            check(n == 4 and t['errors'] == 0, 'Initial identification')
        elif j == 1:
            check(prev['ties'] > 1 or n == 0, 'Paid despite single candidate')
        elif j == 2:
            check(n == (16 if prev['ties'] > 1 or prev['errors'] else 0), 'Third window charge')
        else:
            expected = np.random.default_rng(100*seed+l).permutation(16) < 8
            check(n == 8 and mask == expected.tolist(), 'Validation sample')
        fees.append(fees[-1]+n)
        counts[f'paid_window_{j}'] += n
        counts['windows'] += 1
        counts['two_action_cases'] += 16
    d = z['decision']
    check((d['index'], d['errors'], d['ties'], d['hits'], d['n']) ==
          (t['next'], t['errors'], t['ties'], t['hits'], fees[-1]), 'Decision receipt')
    check(0 <= d['drift'] <= 1e-8 and 0 <= d['step'] < math.inf, 'Geometry')
    return fees


def first_pass(z: dict, fees: list, strict: bool) -> tuple:
    """Return (total paid through first hit, curve index), censor misses at (44,5)."""
    for j, s in enumerate(z['curve']):
        passed = s['pass90'] if strict else s['ba'] >= .80
        if passed:
            return fees[j], j
    return 44, 5


def audit_arm(obj: dict, arm: dict, batches: list, plan: tuple, keys: dict,
              counts: Counter, wrong: list) -> tuple:
    """Separate validation, process hits, publication, frozen predictions and retention."""
    atoms, order, hidden = plan
    mode, rows, seed = arm['mode'], arm['lessons'], obj['seed']
    reset = mode == 'reset'
    check([tuple(z['task']) for z in rows] == order and
          [tuple(z['task']) for z in arm['sealed']] == ([] if reset else hidden), 'Exposure')
    check(len(arm['old']) == 21 and all(o == obj['results'][0]['old'][0] for o in arm['old'])
          and arm['old_end'] == obj['results'][0]['old_end'], 'Atomic accuracy changed')
    for old in (arm['old'][0], arm['old_end']):
        check(len(old) == 4 and all(0 <= v <= 1 and (v*128).is_integer() for v in old),
              'Old accuracy grid')
    deployed = set()
    paid = accepted = 0
    hits = []
    qualified = []
    for l, (z, spec) in enumerate(zip(rows, order)):
        if reset:
            deployed.clear()
        fees = online(z, batches[l], l, seed, counts)
        paid += fees[-1]
        counts['lessons'] += 1
        d = z['decision']
        eligible = d['ties'] == 1 and 8*d['errors'] <= fees[-2] and d['hits'] >= 7
        verdict = ('bind' if d['index'] in deployed else 'add') if eligible else 'freeze'
        check(d['action'] == verdict and (d['step'] > 0) == eligible, 'Admission rule')
        counts[verdict] += 1
        if eligible:
            deployed.add(d['index'])
            accepted += 1
        check(len(z['curve']) == 5 and len(z['release']) == 2 and len(z['end']) == 5,
              'Main panel coverage')
        check((reset and 'track' not in z) or (not reset and len(z['track']) == 20-l
              and z['track'][0] == z['release'][0]), 'Retention panel coverage')
        for s in z['curve'] + z['release'] + z.get('track', []):
            grade(s, keys[spec][0], counts)
        for s in z['end']:
            grade(s, keys[spec][1], counts)
        check(z['curve'][3] == z['curve'][4], 'Validation altered process answers')
        track_change = any(s != z['release'][0] for s in z.get('track', []))
        release = all(s['pass90'] for s in z['release'])
        terminal = all(s['pass90'] for s in z['end'][:2])
        qualified.append(eligible and release and terminal)
        if eligible:
            check(z['curve'][-1] == z['release'][0] == z['release'][1] and
                  z['end'][0] == z['end'][1] and not track_change, 'Published action drift')
            counts['tracked_admissions'] += int(not reset)
            counts['admitted_terminal_failure'] += int(not terminal)
        else:
            check(z['curve'][0] == z['release'][0], 'Frozen T changed during rejected lesson')
            counts['freeze_candidate_vs_release_different'] += int(z['curve'][-1] != z['release'][0])
            counts['freeze_candidate_pass_release_T_fail'] += int(
                z['curve'][-1]['pass90'] and not z['release'][0]['pass90'])
            counts['freeze_release_TP_pass'] += int(release)
            counts['freeze_terminal_TP_pass'] += int(terminal)
            counts['tracked_freezes'] += int(not reset)
            counts['freeze_later_T_changed'] += int(track_change)
        a, b, code = PROGRAMS[d['index']]
        if atoms[a] > atoms[b]:
            # Canonicalize asymmetric non-target tables by exchanging 01 and 10.
            code = (code & 9) | ((code & 2) << 1) | ((code & 4) >> 1)
        implied = sorted((atoms[a], atoms[b]))+[code]
        mismatch = implied != list(spec)
        counts['frozen_wrong_program' if not eligible else 'published_wrong_program'] += int(mismatch)
        if eligible and mismatch:
            wrong.append(dict(seed=seed, mode=mode, lesson_index_zero_based=l, truth=spec, program=implied,
                              decision=d, terminal_pass=terminal, terminal_T=z['end'][0]['ba']))
        n, j = first_pass(z, fees, True)
        n80, j80 = first_pass(z, fees, False)
        check(j80 <= j and n80 <= n, 'Threshold ordering')
        hits.append((n, j, n80))
        counts['paid'] += fees[-1]
        counts['sum_wait90'] += n
        counts['sum_wait80'] += n80
        counts['hits90'] += int(j < 5)
        counts['hits80'] += int(j80 < 5)
        counts['reached_then_frozen'] += int(j < 5 and not eligible)
        counts['release_TP_pass'] += int(release)
        counts['terminal_TP_pass'] += int(terminal)
        counts['qualified'] += int(qualified[-1])
        for idx in range(5):
            counts[f'cum{idx}'] += int(j <= idx)
        for stat in ('first', 'second', 'both'):
            counts[stat] += sum(t[stat] for t in z['trace'])
    if not reset:
        cost = arm['cost']
        check((cost['keys'], cost['programs'], cost['primary']) == (accepted*2, len(deployed), paid),
              'Publication costs')
        for z, spec in zip(arm['sealed'], hidden):
            check(len(z['end']) == 5, 'Missing sealed paraphrase')
            for s in z['end']:
                grade(s, keys[spec][1], counts)
        counts['sealed_tasks'] += len(hidden)
        counts['held_students'] += int(all(qualified) and min(arm['old'][0]+arm['old_end']) >= .90)
    else:
        check(arm['cost'] is None, 'Reset has no cumulative book')
    return hits, paid


def compare_summary(mode: str, c: Counter, reference: dict) -> int:
    """Cross-check aggregates only after every action regrade succeeded."""
    student_count = c['lessons']//20
    values = dict(paid=c['paid']/student_count, total=512+c['paid']/student_count,
                  complete=c['two_action_cases']/student_count,
                  accepted=(c['add']+c['bind'])/student_count, wait=c['sum_wait90']/c['lessons'],
                  n80=c['sum_wait80']/c['lessons'], reached=c['hits90']/c['lessons'],
                  early_pass_freeze=c['reached_then_frozen']/student_count,
                  correct=c['first']/c['two_action_cases'], follow=c['second']/c['two_action_cases'],
                  both=c['both']/c['two_action_cases'], release=c['release_TP_pass']/c['lessons'],
                  qualified=c['qualified']/c['lessons'])
    values.update({f'cum{i}': c[f'cum{i}']/c['lessons'] for i in range(5)})
    if mode != 'reset':
        values['held'] = c['held_students']/student_count
    for k, value in values.items():
        check(math.isclose(reference[k], value, abs_tol=1e-12, rel_tol=0),
              'Aggregate mismatch', mode, k, reference[k], value)
    return len(values)


def main() -> None:
    archive = (OUT/'factor_main.json.gz').read_bytes()
    digest = hashlib.sha256(archive).hexdigest()
    report = json.loads((OUT/'factor_summary.json').read_text())
    data = json.loads(gzip.decompress(archive))
    seeds = list(range(8101, 8133))
    check(report['sha256'] == digest and [x['seed'] for x in data] == report['seeds'] == seeds,
          'Archive integrity')
    check(len({x['version'] for x in data}) == 1, 'Feature version')
    totals = {mode: Counter() for mode in MODES}
    base = Counter()
    wrong, ratios = [], []
    for obj in data:
        seed = obj['seed']
        source = ROOT/'.external'/f'factor_main_{seed}.json'
        if source.exists():
            check(json.loads(source.read_bytes()) == obj, 'Archive differs from private source', seed)
            base['source_files'] += 1
        plan = schedule(seed)
        batches = course(obj, plan[0], base)
        keys = {spec: tuple(rubric(panel, spec) for panel in obj['actions'])
                for spec in plan[1]+plan[2]}
        check(tuple(a['mode'] for a in obj['results']) == MODES, 'Arm list')
        times = {}
        for arm in obj['results']:
            mode = arm['mode']
            try:
                times[mode], _ = audit_arm(obj, arm, batches, plan, keys, totals[mode], wrong)
            except ValueError as exc:
                raise ValueError((seed, mode)) from exc
        ratios.extend((v-u)/v for (u, j, _), (v, k, _) in zip(times['factor'], times['reset'])
                      if j < 5 and k < 5 and v)
    check(len(ratios) == report['defined'] and math.isclose(fmean(ratios),
          report['conditional_transfer'], abs_tol=1e-12, rel_tol=0), 'Transfer')
    checked = sum(compare_summary(m, totals[m], report['means'][m]) for m in MODES)
    total = sum(totals.values(), Counter())
    result = dict(status='passed', sha256=digest, seeds=seeds, shared_base=base,
                  aggregate_checks=checked, transfer_pairs=len(ratios), totals=total,
                  modes=totals, wrong_publications=wrong, notes=[
                      'Main only. Count the shared 512 warm-up labels once per seed. Each arm '
                      'inherits the same base, so each per-student total includes these 512.',
                      'All 128-row action vectors regraded with per-cell hits, balanced accuracy '
                      'and joint thresholds. Panel totals include repeated evaluations, tracks '
                      'and pre/post validation observations. They are not independent samples.',
                      'Wait counts paid first decisions only, from the initial process score. '
                      'Unreached lessons retained as 44. Validation always costs eight decisions.',
                      'Wrong program compares boolean operator and operand identities after '
                      'restoring the base teaching order. It does not assume perfect atoms.',
                      'A freeze retains the prior T prediction at that lesson. Future publication '
                      'may change the score of an unregistered query. Tracked admissions are '
                      'checked separately using the packed action vectors.',
                  ], limitations=[
                      'No model execution, timings, Go suffix replay or independent verification '
                      'of causal ordering. Prefix consistency cannot prove absence of leakage.',
                      'Predicted atom bits, hidden prior masses, alternate program logits and '
                      'per-row old-panel actions were not archived. Candidate optimum, exact '
                      'first-request design, old action identity and projection geometry cannot '
                      'be reconstructed from these receipts alone.',
                      'The audit checks summary point estimates only for selected core metrics. '
                      'No bootstrap interval validation or supplemental cohorts.',
                  ])
    (OUT/'factor_audit.json').write_text(json.dumps(result, indent=2, sort_keys=True,
                                                     allow_nan=False)+'\n')
    print('Archive', digest, 'shared', dict(base), 'summary checks', checked)
    print('All arms', dict(total))


if __name__ == '__main__':
    main()
