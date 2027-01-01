"""E12 paired continuation. Aggregate by independent E11 predecessor, not question."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from experiments import tide_online as m
from experiments.stride_shift import compare
from mqr.studies.tide_challenge import ChallengeTracker
from mqr.studies.tide_filter import INDEX, TRI, Trial, products
from mqr.studies.tide_student import Learner

LOCK = 'ffb20b527dcd700340d99bc92f5d80c6f8ac2b38f7100fe320f484e9abf64fb8'
ARMS = ('active', 'independent', 'direct', 'direct4')
SWITCH = (8, 24, 32, 48, 56)
FIELDS = ('identified', 'qualified', 'paid', 'cost', 'wrong', 'first_right', 'conflict',
          'matched', 'directed', 'score', 'registered', 'after2', 'early', 'posterior')


def true_code(rule: tuple, columns: list[int]) -> int:
    """Evaluation only. Recover the correct signed product in the old column ordering."""
    triple = sorted(4*(k//2)+columns[k % 2] for k in rule[:3])
    idx = int(INDEX[tuple(triple)])
    if idx < 0:
        raise ValueError('Invalid evaluation product')
    return rule[-1]*(idx+1)


def run(parent, arm, packs, prompts, process, final, native, perms, rules, columns) -> tuple:
    s = Learner(parent, 'independent' if arm == 'independent' else 'active')
    if arm in ('direct', 'direct4'):
        s.tracker = ChallengeTracker(arm == 'direct4')
    out, raw, checks = [], [], []
    for t in range(64):
        reference = s.preferred[list(prompts[t][0])]
        proposal = int(Trial(s.tracker.mode, s.tracker.weights(), reference).p.argmax())
        row = m.lesson(s, t, packs[t], prompts[t], process, final, native, perms[t], True)
        raw.append(row)
        # Everything below operates after the full lesson, never in offer/feedback.
        code = true_code(rules[t], columns)
        ep, bits, _, y, _ = packs[t][0]
        first = row['trace'][0]
        i, j = first['rows']
        support = (TRI[proposal]//4).tolist()
        diff = np.flatnonzero(ep.truth[i, :, 0] != ep.truth[j, :, 0]).tolist()
        pred = products(bits)[[i, j], proposal]
        item = {k:row[k] for k in ('t','question','paid','cost','score','qualified','registered',
                                    'wrong','code','proposal','after2','posterior','drift','monitor')}
        item.update(identified=row['proposal'] == code, first_right=first['code'] == code,
                    first=first['code'], expected=code, prior_column=proposal, early=row['paid'] == 10,
                    directed=getattr(s.tracker, 'directed', False), rows=[i,j],
                    support=support, diff=diff, matched=support == diff,
                    conflict=bool(pred.prod() != y[i]*y[j]))
        out.append(item)
        if (t+1) % 8 == 0:
            checks.append(m.check_all(s, prompts[:t+1]))
    if s.tracker.finished != 64 or s.paid != sum(r['paid'] for r in out):
        raise ArithmeticError('Invalid teaching ledger')
    return dict(rows=out, paid=s.paid, protected=checks), raw


def study(seed: int) -> dict:
    event, forms = m.inputs()
    student, source = m.previous(seed, event)
    ids, rules, perms = m.course(seed)
    bank = m.lang.questions()
    prompts = [(m.TRIPLES[k], k, [(m.lang.bodies(f, *m.TRIPLES[k]), q)
                for f, q in zip(m.lang.FAMILIES, bank[m.TRIPLES[k]])]) for k in ids]
    with np.load(m.lang.CACHE, allow_pickle=False) as z:
        native = {k:z[name].reshape(4,120,3) for k, name in
                  [('forced','native_forced'), ('native','native_top_sign'), ('calibrated','calibrated_top_sign')]}
    packs, process, final, _, layouts = m.material(seed, student, forms, event, rules)
    old = student.parent.source.book.base
    columns = []
    for k in (0, 2):
        slot, exact = old.retrieve(forms[0][k])
        if not exact or slot not in old.atoms:
            raise ValueError('Missing E7 axis')
        columns.append(old.atoms.index(slot))
    streams, original = {}, {}
    for arm in ARMS:
        streams[arm], raw = run(student, arm, packs, prompts, process, final, native, perms, rules, columns)
        if arm in ARMS[:2]:
            original[arm] = raw
        if arm == 'direct4' and any(x['paid'] < 12 for x in streams[arm]['rows']):
            raise ArithmeticError('Premature stopping')
    blob = (m.DATA/f'tide_{seed}.json').read_bytes()
    ref = json.loads(blob)
    if ref['parent'] != source or ref['layouts'] != layouts or ref['ids'] != ids:
        raise ValueError('Original inputs changed')
    for arm in ARMS[:2]:
        compare(original[arm], ref['streams'][arm]['rows'], f'{seed}/{arm}')
    print(seed, 'verified', flush=True)
    return dict(seed=seed, parent=source, log=m.digest(blob), columns=columns, streams=streams)


def summary(students: list) -> dict:
    if [r['seed'] for r in students] != list(range(13301, 13333)):
        raise ValueError('Incomplete set of students')
    boot = np.random.default_rng(13381).integers(32, size=(10000,32))

    def stats(x):
        lo, hi = np.quantile(x[boot].mean(1), [.025,.975], axis=0)
        return dict(zip(FIELDS, np.stack([x.mean(0),lo,hi], axis=1).tolist()))

    report = {}
    for name, idx in [('all',range(64)), ('switch',SWITCH), ('other',[i for i in range(64) if i not in SWITCH])]:
        x = {arm:np.asarray([[[s['streams'][arm]['rows'][i][k] for k in FIELDS] for i in idx]
                             for s in students],float).mean(1) for arm in ARMS}
        for arm in ARMS[2:]:
            for control in ARMS[:2]:
                x[arm+'-'+control] = x[arm]-x[control]
        x['direct4-direct'] = x['direct4']-x['direct']
        report[name] = {k:stats(v) for k,v in x.items()}
    return report


if __name__ == '__main__':
    plan = (m.ROOT/'analysis/tide_challenge.md').read_bytes().split(b'<!-- end-methods -->')[0]
    if m.digest(plan+b'<!-- end-methods -->\n') != LOCK:
        raise ValueError('Changed study plan')
    with ProcessPoolExecutor(max_workers=4) as pool:
        students = list(pool.map(study, range(13301,13333)))
    result = dict(plan=LOCK, script=m.digest(Path(__file__).read_bytes()),
                  learner=m.digest((m.ROOT/'mqr/studies/tide_challenge.py').read_bytes()),
                  students=students, summary=summary(students))
    (m.ROOT/'analysis/results/tide_challenge.json').write_text(json.dumps(result, separators=(',', ':'), allow_nan=False))
