"""E12. Late questions with repeated unannounced changes in the uses of old skills."""
from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np

from experiments.stride_arena import draw
from experiments.stride_online import DATA, ROOT, curriculum, digest, inputs, predecessor
from mqr.studies import stride_checkpoint, tide_language as lang

TRIPLES = lang.TRIPLES
PLAN = ROOT/'analysis/tide_plan.md'
STAGES = ('A', 'B', 'B', 'A', 'C', 'C', 'B', 'A')


def schedule(seed: int) -> tuple:
    """Teacher only. Return fresh triples, hidden response functions and unseen coordinate changes."""
    rng = np.random.default_rng([seed, 12077])
    mapping = curriculum(seed-2000)[0]
    eligible = [i for i, triple in enumerate(TRIPLES) if len({mapping[k]//2 for k in triple}) == 3]
    ids = rng.permutation(eligible).tolist()[:64]
    slots = rng.permutation(5).tolist()
    a, b, c = slots[:3]
    swap = list(range(5))
    swap[a], swap[b] = b, a
    cycle = list(range(5))
    cycle[b], cycle[c], cycle[slots[3]] = c, slots[3], b
    maps = {'A': list(range(5)), 'B': swap, 'C': cycle}
    rules, perms = [], []
    for step, i in enumerate(ids):
        perm = maps[STAGES[step//8]]
        atoms = [mapping[k] for k in TRIPLES[i]]
        rules.append((*[2*perm[k//2]+k % 2 for k in atoms], int(rng.choice([-1, 1]))))
        perms.append(perm.copy())
    return ids, rules, perms


def course(seed: int) -> tuple:
    """Add 16 held-out exercises. Neither the probe order nor their labels reach the live student."""
    ids, rules, perms = schedule(seed)
    rng = np.random.default_rng([seed, 12078])
    mapping = curriculum(seed-2000)[0]
    reserve = [i for i, triple in enumerate(TRIPLES) if i not in ids and
               len({mapping[k]//2 for k in triple}) == 3]
    for j, i in enumerate(rng.permutation(reserve).tolist()):
        p = perms[8 if j < 8 else 32]
        axes = [mapping[k] for k in TRIPLES[i]]
        rules.append((*[2*p[k//2]+k % 2 for k in axes], int(rng.choice([-1, 1]))))
        ids.append(i)
        perms.append(p.copy())
    return ids, rules, perms


def previous(seed: int, event: np.ndarray) -> tuple:
    parent, root = predecessor(seed-4000, event)
    raw = (DATA/f'stride_{seed-2000}_qwen_40.e11').read_bytes()
    student, _ = stride_checkpoint.load(raw, parent, root)
    if len(student.ledger) != 45 or student.mode != 'qwen':
        raise ValueError('Wrong precursor')
    return student, digest(raw)


def label(truth: np.ndarray, rule: tuple) -> np.ndarray:
    a, b, c, polarity = rule
    x = truth[:, :, :2].reshape(-1, 10)
    return polarity*x[:, a]*x[:, b]*x[:, c]


def material(seed: int, parent, forms, event: np.ndarray, rules: list) -> tuple:
    from mqr.studies.stride_fold import GuardedEncoder
    from mqr.studies.compose_student import sign
    from mqr.studies.tide_filter import products
    base = 350000000+10000*(seed-13301)
    layouts = []

    def record(ep):
        layouts.append(tuple(sorted(ep.moves[0, :20].tolist())))
        return ep

    encoder = GuardedEncoder(parent.parent, event)
    proof = encoder.verify(*[[record(draw(base+7000+j*20+k, 12*j)).moves
                              for k in range(4)] for j in range(2)])
    if not proof['folded']:
        raise ArithmeticError('Unexpected change under compression')
    samples = []
    for t, rule in enumerate(rules):
        pack = []
        for j in range(12):
            ep = record(draw(base+t*12+j, 2*(j % 6)))
            f = encoder.encode(ep.moves)
            axis = (seed+t+j) % 2
            follow = np.stack([sign(encoder.old.book.score(f.base, forms[0][2*axis+k]))
                               for k in (0, 1)], axis=1)
            rows = np.sort(np.random.default_rng([seed, 127, t, j]).choice(32, 2, replace=False))
            pack.append((ep, f.bits, rows, label(ep.truth, rule), follow))
        samples.append(pack)

    def panel(block: int) -> tuple:
        bank = {}
        for i in range(2000):
            ep = draw(base+2000*block+i, 12+(i % 7)*2)
            idx = int((ep.truth[0, :, 0] == ep.truth[0, :, 1]).astype(int) @ (1 << np.arange(5)))
            if block == 1 and idx.bit_count() % 2:
                continue
            bank.setdefault(idx, ep)
            if len(bank) == 16*block:
                break
        if len(bank) != 16*block:
            raise ArithmeticError('Missing orientation')
        x = products(np.vstack([encoder.encode(record(ep).moves).bits for ep in bank.values()]))
        truth = np.vstack([ep.truth for ep in bank.values()])
        y = np.stack([label(truth, rule) for rule in rules])
        avg = y.astype(float) @ x.astype(float) / len(x)
        acc = np.column_stack([np.full(len(rules), .5), .5+.5*avg, .5-.5*avg[:, ::-1]])
        return acc, x, y

    process = panel(1)[0]
    final = panel(2)
    if len(set(layouts)) != len(layouts):
        raise ValueError('Initial board shared across partitions')
    return samples, process, final, proof, digest(np.asarray(layouts, dtype='<i8').tobytes())


def packed(x: np.ndarray) -> str:
    return np.packbits(x > 0).tobytes().hex()


def lesson(s, t: int, samples: list, prompts: list, process: np.ndarray,
           final: tuple, native: dict, perm: list, verbose: bool) -> dict:
    from mqr.studies.compose_student import sign
    from mqr.studies.tide_filter import MAPS, value
    key, i, forms = prompts
    w = s.tracker.weights()
    true_map = int((MAPS == perm).all(1).argmax())
    trace, paid = [], s.paid
    for j, (ep, bits, lottery, y, follow) in enumerate(samples):
        score, req = s.offer(bits, *forms[int(j >= 8)], lottery)
        a = sign(score)
        game = ep.fork()
        game.play(a)
        branch, _ = game.reply()
        second = follow[np.arange(32), branch]
        game.finish(second)
        correct = game.feedback(y, np.isin(np.arange(32), req))
        item = s.feedback(correct)
        if game.paid != len(req) or game.complete != 32 or correct != (y[req] == a[req]).tolist():
            raise ArithmeticError('Transaction diverged')
        item.update(online=int((a == y).sum()))
        if verbose:
            item.update(rows=req.tolist(), verdict=correct, actions=packed(a), second=packed(second))
        trace.append(item)
    d = trace[-1]['decision']
    code = s.read(key, forms[0][1])
    if code != d['code'] or s.paid-paid != d['paid'] or any(
            s.read(key, q) != code for _, q in forms[1:]):
        raise ArithmeticError('Reading the protected question changed the answer')
    n80 = next((item['n'] for item in trace[:8] if process[t, item['code']] >= .80), None)
    terminal, x, truth = final
    bit = value(x, code)
    indices = bit.astype(int)+1
    scores = {}
    for method, bank in native.items():
        z = bank[:, i, :][:, indices]
        scores[method] = np.mean(z == truth[t], axis=1).tolist()
    if not np.all(np.array(scores['forced']) == terminal[t, code]):
        raise ArithmeticError('Different event and vocabulary scores')
    ok = bool(code and min(scores['forced'][:2]) >= .90)
    row = dict(t=t, question=i, code=code, paid=d['paid'], cost=d['paid'] if ok else 24,
               registered=bool(code), qualified=ok, wrong=bool(code and not ok), scores=scores,
               score=terminal[t, code], native_ok=bool(code and min(scores['native'][:2]) >= .90),
               after2=process[t, trace[0]['code']], n80=n80, capped=n80 or 16, reached=n80 is not None,
               online=sum(r['online'] for r in trace)/384, prior=float(w[true_map]),
               posterior=float(s.tracker.weights()[true_map]), step=d['step'], drift=d['drift'],
               proposal=trace[-1]['code'], reasons=d['reasons'], monitor=d['monitor'], train=d['train'])
    if verbose:
        row.update(trace=trace, endpoint=packed(sign(bit+forms[0][1].bias)))
    return row


def check_all(s, prompts: list) -> float:
    from mqr.studies.tide_student import decode, PAIRS, TRI
    expected = [(i, v, PAIRS) for i, v in enumerate(s.parent.codes)]
    for key, _, forms in prompts:
        if key in s.index:
            expected.append((s.index[key], s.ledger[key]['code'], TRI))
            if s.read(key, forms[3][1]) != s.ledger[key]['code']:
                raise ArithmeticError('A historical paraphrase drifted')
    if len(expected)*2 != len(s.c):
        raise ArithmeticError('Missing historical prompt')
    pred = s.c @ s.w.T
    if any(decode(pred[2*k+j], dictionary) != code
           for k, code, dictionary in expected for j in (0, 1)):
        raise ArithmeticError('A protected action code drifted')
    return s.check()


def study(seed: int) -> dict:
    from mqr.studies.tide_filter import MODES
    from mqr.studies.tide_student import Learner
    start = perf_counter()
    event, forms = inputs()
    student, source = previous(seed, event)
    ids, rules, perms = course(seed)
    bank = lang.questions()
    prompts = [(TRIPLES[k], k, [(lang.bodies(f, *TRIPLES[k]), q)
                for f, q in zip(lang.FAMILIES, bank[TRIPLES[k]])]) for k in ids]
    with np.load(lang.CACHE, allow_pickle=False) as z:
        native = {k:z[name].reshape(4, 120, 3) for k, name in
                  [('forced','native_forced'), ('native','native_top_sign'), ('calibrated','calibrated_top_sign')]}
    samples, process, final, proof, layouts = material(seed, student, forms, event, rules)
    out = dict(seed=seed, parent=source, plan=digest(PLAN.read_bytes()), layouts=layouts,
               rules=rules, ids=ids, changes=perms, verified=proof, streams={}, probes={},
               preparation=perf_counter()-start, old_paid=student.paid)
    for mode in MODES:
        s = Learner(student, mode)
        rows, teaching, checking, probe_cost = [], 0., 0., 0.
        for t in range(64):
            if mode == 'active' and t in (8, 16, 24, 32, 40, 48):
                before = perf_counter()
                base = 64 if t <= 24 else 72
                for ablate in ([False, True] if t in (24, 48) else [False]):
                    k = str(t)+('_without' if ablate else '')
                    out['probes'][k] = [lesson(s.fork(ablate), h, samples[h], prompts[h], process,
                                                final, native, perms[h], False) for h in range(base, base+8)]
                probe_cost += perf_counter()-before
            before = perf_counter()
            rows.append(lesson(s, t, samples[t], prompts[t], process, final, native, perms[t], True))
            teaching += perf_counter()-before
            if (t+1) % 8 == 0:
                before = perf_counter()
                check_all(s, prompts[:t+1])
                checking += perf_counter()-before
        if s.paid != sum(x['paid'] for x in rows) or s.tracker.finished != 64:
            raise ArithmeticError('Incorrect balance')
        out['streams'][mode] = dict(rows=rows, paid=s.paid, released=len(s.index),
            memory=dict(weights=s.w.nbytes, protected=s.c.nbytes, targets=s.expected.nbytes,
                        new_keys=len(s.index)*2*513*8, beliefs=s.tracker.mass.nbytes+s.tracker.fast.nbytes),
            seconds=teaching, checking=checking, probes=probe_cost, max_drift=s.check())
        print(seed, mode, s.paid, len(s.index), round(perf_counter()-start, 1), flush=True)
    out['elapsed'] = perf_counter()-start
    (DATA/f'tide_{seed}.json').write_text(json.dumps(out, separators=(',', ':'), allow_nan=False))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=range(13301, 13333), required=True)
    study(parser.parse_args().seed)
