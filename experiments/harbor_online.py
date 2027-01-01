"""E13. Continue the real E12 students with changes in both coordinates and combination laws."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter

import numpy as np

from experiments.stride_arena import draw
from experiments.tide_online import DATA, ROOT, TRIPLES, curriculum, digest, inputs, packed, previous
from mqr.studies import harbor_prompt, stride_language, tide_checkpoint, tide_language
from mqr.studies.compose_student import sign
from mqr.studies.harbor_rule import MODES, TABLES, parts, rotation
from mqr.studies.harbor_student import Student, verify
from mqr.studies.stride_fold import GuardedEncoder
from mqr.studies.tide_filter import TRI

PLAN = ROOT/'analysis/harbor_plan.md'
SEEDS = range(15301, 15333)


def ancestor(seed: int, event: np.ndarray) -> tuple:
    old, root = previous(seed-2000, event)
    blob = (DATA/f'tide_{seed-2000}_64.e12').read_bytes()
    student, _ = tide_checkpoint.load(blob, old, root)
    if len(student.ledger) != 64 or student.tracker.mode != 'active':
        raise ValueError('Unexpected E12 source')
    return student, digest(blob)


def course(seed: int) -> tuple:
    """Private to the evaluator. The council name never identifies a table or schedule."""
    rng = np.random.default_rng([seed, 15001])
    refs = curriculum(seed-4000)[0]
    ids = rng.permutation([i for i,k in enumerate(TRIPLES)
                           if len({refs[j]//2 for j in k}) == 3]).tolist()
    order = rng.permutation(5).tolist()
    a, b, c = [list(range(5)) for _ in range(3)]
    u, v = rng.choice(5, 2, replace=False).tolist()
    b[u], b[v] = v, u
    for i, j in zip(order, order[1:]+order[:1]):
        c[i] = j
    lens = [8, 8]+rng.permutation([5, 6, 7, 9, 10, 11]).tolist()
    maps = [a,b,c,a,a,c,b,a,a,a]
    schedule = [j for j,k in enumerate(lens+[8,8]) for _ in range(k)]
    rules = []
    for i,j in zip(ids,schedule,strict=True):
        p = maps[j]
        xyz = [2*p[refs[k]//2]+refs[k] % 2 for k in TRIPLES[i]]
        rules.append((*xyz, j in (4,5,9), int(rng.choice([-1,1]))))
    return ids, lens, rules


def truth(x: np.ndarray, rule: tuple) -> np.ndarray:
    """Independent teacher on real locations only, never the student's slots or table indices."""
    i, j, k, exact, direction = rule
    a, b, c = x[:, :, :2].reshape(len(x), 10)[:, [i,j,k]].T
    return direction*np.where(a+b+c == 1 if exact else a+b+c > 0, 1, -1)


def material(seed: int, student, forms: list, event: np.ndarray, rules: list) -> tuple:
    base = 540000000+(seed-15301)*10000
    encoder = GuardedEncoder(student.parent.parent, event)
    layouts = set()

    def arena(k: int, delay: int):
        board = draw(base+k, delay)
        layout = tuple(sorted(board.moves[0,:20].tolist()))
        if layout in layouts:
            raise ValueError('Layout leaked')
        layouts.add(layout)
        return board

    proof = encoder.verify(*[[arena(7000+20*j+i, 16*j).moves for i in range(4)] for j in range(2)])
    if not proof['folded']:
        raise ArithmeticError('Unverified state fold')
    training = []
    for t,rule in enumerate(rules):
        windows = []
        for j in range(12):
            ep = arena(12*t+j, 2*(j % 6))
            frame = encoder.encode(ep.moves)
            choices = np.sort(np.random.default_rng([seed, 151, t, j]).choice(32, 2, replace=False))
            branch = (t+j+seed) % 2
            follow = np.stack([sign(encoder.old.book.score(frame.base, forms[0][2*branch+h]))
                               for h in (0,1)], axis=1)
            windows.append((ep, frame.bits, choices, truth(ep.truth, rule), follow))
        training.append(windows)

    def panel(start: int, n: int) -> tuple:
        seen = set()
        bits, answers = [], []
        for i in range(1800):
            ep = arena(start+i, 12+2*(i % 7))
            parity = tuple(ep.truth[0,:,0] == ep.truth[0,:,1])
            if parity in seen or n == 16 and sum(parity) % 2:
                continue
            seen.add(parity)
            bits.append(encoder.encode(ep.moves).bits)
            answers.append(ep.truth)
            if len(seen) == n:
                all_truth = np.vstack(answers)
                return np.vstack(bits), np.stack([truth(all_truth, r) for r in rules])
        raise ValueError('Panel missing orientations')

    process, final = panel(2000, 16), panel(4000, 32)
    old = encoder.encode(np.vstack([arena(7800+j,24).moves for j in range(2)]))
    fingerprint = digest(np.array(sorted(layouts), dtype='<i8').tobytes())
    return training, process, final, old, proof, fingerprint


def old_scores(student, frame, bank: list) -> np.ndarray:
    """Previous two- and three-name tasks including failed publications."""
    return np.stack([student.answer(frame, text, q) for text,q in bank])


def legacy(student) -> list:
    pairs, triples = stride_language.questions(), tide_language.questions()
    bank = [(stride_language.bodies(f,*key), q) for key in student.parent.ledger
            for f,q in zip(stride_language.FAMILIES, pairs[key], strict=True)]
    bank.extend((tide_language.bodies(f,*key), q) for key in student.ledger
                for f,q in zip(tide_language.FAMILIES, triples[key], strict=True))
    return bank


def run(s: Student, t: int, ctx: tuple, receipts: list | None = None) -> dict:
    lessons, proc, exam, ids, programs, prompts, vocab = ctx
    question = TRIPLES[ids[t]]
    prompt = prompts[question]
    journal, paid = [], s.paid
    for j, (ep, bits, lottery, y, follow) in enumerate(lessons[t]):
        body, query = prompt[int(j>=8)]
        score, req = s.offer(bits, body, query, lottery)
        action = sign(score)
        game = ep.fork()
        game.play(action)
        branch, _ = game.reply()
        second = follow[np.arange(32), branch]
        game.finish(second)
        verdict = game.feedback(y, np.isin(np.arange(32), req))
        if (game.complete != 32 or game.paid != len(req)
                or verdict != (action[req] == y[req]).tolist()):
            raise ArithmeticError('Unfinished or incorrectly billed episode')
        state = s.feedback(verdict)
        if receipts is not None:
            receipts.append(tide_checkpoint.receipt(body,query,bits,lottery,action,req,verdict))
        journal.append(dict(**state, ids=req.tolist(), issued=packed(action), second=packed(second),
                            verdict=verdict, online=int((action == y).sum())))
    d = journal[-1]['decision']
    if s.paid-paid != d['paid'] or any(s.read(question,q) != d['code'] for _,q in prompt):
        raise ArithmeticError('Program or charge mismatch')
    code = d['code']
    proposal = journal[-1]['code']
    expected = programs[t]
    cur = rotation(exam[0], code)
    goal = exam[1][t]
    if code:
        col, op, direction = parts(code)
        count = (exam[0].reshape(len(cur),20)[:,TRI[col]] > 0).sum(1)
        if not np.array_equal(cur, direction*TABLES[op,count]):
            raise ArithmeticError('Counter changed the action')
    forced = [float(np.mean(sign(q.bias+cur)==goal)) for _,q in prompt]
    native = [float(np.mean(row[cur+1]==goal)) for row in vocab[ids[t]]]
    ok = bool(code and min(forced[:2]) >= .9)
    acc = {}
    for w in journal[:8]:
        trial = w['code']
        if trial not in acc:
            acc[trial] = float(np.mean(rotation(proc[0],trial) == proc[1][t]))
    n80 = next((w['n'] for w in journal[:8] if acc[w['code']] >= .8), None)
    if any(w['code'] != proposal for w in journal[8:]):
        raise ArithmeticError('Monitoring changed the proposal')
    return dict(t=t, key=ids[t], paid=d['paid'], teach=journal[-1]['n'], monitor=journal[-1]['m'],
                qualified=ok, cost=d['paid'] if ok else 24, released=bool(code),
                wrong=bool(code and not ok), proposal=proposal, identified=expected == proposal,
                correct_table=parts(expected)[1] == parts(proposal)[1],
                signed_wrong=bool(code and expected!=code), step=d['step'], drift=d['drift'],
                gap=d['gap'], reasons=d['reasons'], forced=forced, native=native,
                native_ok=bool(code and min(native[:2]) >= .9), n80=n80, reached=n80 is not None,
                capped=n80 or 16, score=forced[0], after2=acc[journal[0]['code']],
                after4=acc[journal[1]['code']], online=sum(w['online'] for w in journal)/384,
                audit_error=int(journal[-1]['m']-d['monitor']), trace=journal)


def setup(seed: int) -> tuple:
    event, forms = inputs()
    parent, root = ancestor(seed, event)
    ids, lens, rules = course(seed)
    prompts, vocab = harbor_prompt.bank()
    training, proc, exam, old, proof, layouts = material(seed, parent, forms, event, rules)
    # Audit-only codes for exact identification. Physical reference indices do not reach the learner.
    base = parent.parent.parent.source.book.base
    cols = []
    for j in (0, 2):
        pos, exact = base.retrieve(forms[0][j])
        if not exact:
            raise ValueError('Old atom missing')
        cols.append(base.atoms.index(pos))
    programs = []
    for i,j,k,exact,pol in rules:
        triple = sorted(4*(a//2)+cols[a % 2] for a in (i,j,k))
        x, = np.flatnonzero((TRI == triple).all(1))
        programs.append(int((7*x+(3 if exact else 4)+1)*(-pol if exact else pol)))
    ctx = training, proc, exam, ids, programs, prompts, vocab
    return parent, ctx, old, dict(seed=seed, parent=root, layouts=layouts, proof=proof,
                ids=ids, lens=lens, rules=rules, programs=programs, plan=digest(PLAN.read_bytes()))


def study(seed: int) -> None:
    start = perf_counter()
    parent, ctx, old, data = setup(seed)
    bank = legacy(parent)
    before = old_scores(parent,old,bank)
    lens = data['lens']
    data.update(preparation=perf_counter()-start, streams={}, probes={}, old_scores=before.size)
    tests = {0:(64,'major_pre'), 8:(64,'major_post'), sum(lens[:4]):(72,'exact_pre'),
             sum(lens[:5]):(72,'exact_post')}
    for mode in MODES:
        s = Student(parent, mode)
        rows, seconds, drift = [], 0., []
        for t in range(64):
            if mode == 'early' and t in tests:
                offset, prefix = tests[t]
                settings = [('full', [True,True])]
                if prefix.endswith('post'):
                    settings.extend([('no_place',[False,True]), ('no_law',[True,False]), ('reset',[False,False])])
                for tag, use in settings:
                    results = []
                    for i in range(offset,offset+8):
                        u = s.fork()
                        u.context.use = use
                        results.append(run(u, i, ctx))
                    data['probes'][prefix+'_'+tag] = results
            begin = perf_counter()
            rows.append(run(s,t,ctx))
            seconds += perf_counter()-begin
            if (t+1) % 8 == 0:
                verify(s)
            if (t+1) in (32,64):
                drift.append(int(np.sum(old_scores(s.previous(),old,bank)!=before)))
        if sum(r['paid'] for r in rows) != s.paid or any(drift):
            raise ArithmeticError('Changed charges or old scores')
        data['streams'][mode] = dict(rows=rows, seconds=seconds, paid=s.paid, drift=drift,
                                    weights=s.w.nbytes, keys=s.c.nbytes, targets=s.expected.nbytes,
                                    basis=s.q.nbytes, belief=sum(a.nbytes for a in s.context.mass+s.context.fast))
    data['seconds'] = perf_counter()-start
    out = DATA/f'harbor_{seed}.json'
    out.write_text(json.dumps(data, separators=(',',':'),allow_nan=False))
    print(seed, round(data['seconds'],2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=5, choices=range(1,9))
    p.add_argument('--seed', type=int, choices=SEEDS)
    args = p.parse_args()
    if args.seed is not None:
        study(args.seed)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(study,SEEDS))
