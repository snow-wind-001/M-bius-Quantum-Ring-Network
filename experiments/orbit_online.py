"""Continue the E9b students on legal, matched-board late questions over three intervals."""
from __future__ import annotations

import argparse
import hashlib
import json
from time import perf_counter

import numpy as np

from experiments.factor_online import questions as factor_questions, syllabus, inputs, version, ROOT
from experiments.orbit_arena import draw
from experiments.weave_switch import schedule
from mqr.studies import factor_language as fl, weave_language as wl, orbit_language as ol
from mqr.studies.compose_student import sign
from mqr.studies.orbit_checkpoint import close, receipt, restore, seal
from mqr.studies.orbit_state import Encoder
from mqr.studies.orbit_student import Orbit, Trial, MODES, USES, features, residual
from mqr.studies.weave_checkpoint import load

DATA = ROOT/'.external'


def course(seed: int) -> tuple[list, list[int]]:
    """Teacher-only signed combinations. A rule's scope is never passed to the student."""
    rng = np.random.default_rng([seed, 10001])
    unary = rng.integers(2, size=3)
    tasks = [(0,), (1,), (0,), (2,), (1,), (2,)]
    single = []
    for (a,) in tasks:
        single.append([4*a+int(unary[a])])
        unary[a] ^= 1
    pairs = [(0, 1), (0, 2), (1, 2)]
    masks = [rng.permutation(4) for _ in pairs]
    double = [[4*u+int(col[j]//2), 4*v+int(col[j] % 2)]
              for j in range(3) for (u, v), col in zip(pairs, masks)]
    rules = [(f, int(rng.choice([-1, 1]))) for f in single+double] + [([], 0)]
    return rules, rng.permutation(16).tolist()


def target(bits: np.ndarray, spec: tuple, seed: int) -> np.ndarray:
    """Evaluator only. The null lesson independently permutes a balanced target per board."""
    idx, polarity = spec
    if idx:
        return polarity*bits.reshape(-1, 12)[:, idx].prod(1)
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(np.repeat([1, -1], 8)) for _ in range(len(bits)//16)])


def packed(a: np.ndarray) -> str:
    return ''.join(np.array(['-', '0', '+'])[a.astype(int)+1].tolist())


def history(seed: int, section: int, j: int, delay: int):
    return draw(seed*100000+section*1000+j, delay)


def questions(seed: int, source, forms: list) -> list:
    """Legacy registered and unregistered queries. Counts include the two new languages."""
    out = [('base', q, '') for q in forms[0][:4]]
    old = factor_questions()
    for s, rec in zip(syllabus(seed)[1], source.book.receipts, strict=True):
        if rec['action'] in ('add', 'bind'):
            out.extend(('factor' if i < 2 else 'factor_held', q, fl.bodies(fl.FAMILIES[i], *s))
                       for i, q in enumerate(old[s]))
    prev = wl.questions()
    for name, rec in zip(schedule(seed)[3], source.log, strict=True):
        if rec['release'] == 'add':
            out.extend(('weave' if i < 2 else 'weave_held', q, wl.bodies(wl.FAMILIES[i], name))
                       for i, q in enumerate(prev[name]))
    return out


def encode_panel(encoder: Encoder, episodes: list, slots: tuple, compact: bool) -> tuple:
    frames = [encoder.encode(e.moves, slots, compact) for e in episodes]
    return np.concatenate([f.bits for f in frames]), np.concatenate([e.truth for e in episodes])


def perform(trial: Trial, encoder: Encoder, ep, q, body, spec, rnd: int, forms, axis: int) -> tuple:
    s = trial.student
    frame = encoder.encode(ep.moves, s.shadow, s.folded)
    a, buy = trial.offer(frame.bits, q, body)
    turn = ep.fork()
    turn.play(a)
    branch, added = turn.reply()
    # The A gate has closed. Verify its exact contents after the two actual responses.
    later = encoder.encode(np.column_stack((ep.moves, added)), (0,), False)
    if not np.array_equal(frame.base, later.base):
        raise AssertionError('Response changed an earlier write')
    second = np.empty(16, dtype=int)
    for k in (0, 1):
        where = branch == k
        if where.any():
            second[where] = sign(s.source.score(later.base[where], forms[0][2*axis+k]))
    turn.finish(second)
    y = target(ep.truth, spec, rnd)
    verdict = turn.feedback(y, buy)
    row = trial.feedback(verdict)
    if turn.complete != 16 or turn.paid != row['n'] or verdict != (y[buy] == a[buy]).tolist():
        raise AssertionError('Invalid turn or bill')
    secondary_y = ep.truth[np.arange(16), 0, axis+2*branch]
    extra = dict(second=packed(second), branch=branch.tolist(), correct_first=int((a == y).sum()),
                 axis=axis, correct_both=int(((a == y) & (second == secondary_y)).sum()),
                 completed=turn.complete)
    return dict(**row, **extra), frame.bits[buy].tolist(), frame


def transfer(s: Orbit, seed: int, rules, names, episodes, panels, encoder, forms, query, legacy,
             source_id: str, witness, save: bool) -> dict:
    audit, exam = panels
    examine = lambda: encode_panel(encoder, exam, tuple(sorted(s.stored)), s.folded)
    audit_bits, audit_y = encode_panel(encoder, audit, s.shadow, s.folded)
    audit_x = features(audit_bits)
    lessons, receipts, releases = [], [], []
    seconds = 0.
    for i, (spec, name, windows) in enumerate(zip(rules, names, episodes, strict=True)):
        y = target(audit_y, spec, seed*1000+i)
        keys, words = query[name], [ol.bodies(f, name) for f in ol.FAMILIES]
        rng = seed*1000+500+i
        trial = Trial(s, rng)
        trace, paid = [], []
        curve = [dict(n=0, acc=float((sign(keys[0].bias+np.zeros(len(y))) == y).mean()))]
        pre = sorted(s.stored)
        for j, ep in enumerate(windows):
            start = perf_counter()
            k = int(j >= 8)
            row, observed, frame = perform(trial, encoder, ep, keys[k], words[k], spec,
                                            seed*10000+100*i+j, forms, (seed+i+j) % 2)
            seconds += perf_counter()-start
            trace.append(row)
            paid.append(observed)
            if j < 8 and row['n']:
                acc = np.mean(sign(keys[0].bias+residual(audit_x, trial.proposal)) == y)
                curve.append(dict(n=trial.paid, acc=float(acc)))
        decision = trial.result
        receipts.append(receipt(trial, rng, paid))
        if decision['paid'] != sum(r['n'] for r in trace):
            raise ArithmeticError('Invalid feedback count')
        if decision['code']:
            releases.append((keys, words, decision['code']))
        for old_keys, old_words, c in releases:
            for q, body in zip(old_keys, old_words):
                idx = s.locate(q, body)
                if idx is None or s.code(idx) != c:
                    raise ArithmeticError('Earlier behavior changed at a lesson boundary')
        lessons.append(dict(trace=trace, decision=decision, curve=curve, prior=trial.prior.tolist(),
                            previous=pre, train_state=frame.state_bytes, train_peak=frame.peak_bytes,
                            train_dense=frame.dense))
    # Verify closing extra rings against separate, unlabelled histories only.
    closure, saved, evidence = None, None, None
    if s.mode == 'grow' and len(s.stored) > 1:
        evidence = [x.moves.tolist() for x in witness]
        closure = close(s, encoder, [x.moves for x in witness])
    if s.mode == 'grow':
        blob = seal(s, source_id, receipts, evidence)
        other = restore(blob, s.source, source_id, encoder)
        if (other.ledger != s.ledger or not np.array_equal(other.w, s.w)
                or not np.array_equal(other.c, s.c)):
            raise ArithmeticError('Resume mismatch')
        saved = dict(bytes=len(blob), digest=hashlib.sha256(blob).hexdigest())
        if save:
            (DATA/f'orbit_{seed}.e10').write_bytes(blob)
        s = other
    begin = perf_counter()
    final, raw = examine()
    inference = perf_counter()-begin
    frame = encoder.encode(exam[0].moves, tuple(sorted(s.stored)), s.folded)
    for i, (spec, name, lesson) in enumerate(zip(rules, names, lessons, strict=True)):
        keys = query[name]
        y = target(raw, spec, seed*1000+950)
        output, actions, accuracy, locations = [], [], [], []
        for k, q in enumerate(keys):
            body = ol.bodies(ol.FAMILIES[k], name)
            t = perf_counter()
            values = s.predict(final, q, body)
            inference += perf_counter()-t
            a = sign(q.bias+values)
            output.append(packed(values))
            actions.append(packed(a))
            accuracy.append(float((a == y).mean()))
            locations.append(s.locate(q, body))
        if not lesson['decision']['code'] and any(p is not None for p in locations):
            raise ArithmeticError('Frozen lesson acquired a binding')
        lesson.update(end=output, actions=actions, truth=packed(y), accuracy=accuracy, located=locations)
    old = {}
    for grp, q, body, ref in legacy:
        current = s.respond(frame, q, body)
        group = old.setdefault(grp, dict(actions=0, flips=0, max_drift=0.))
        group['actions'] += len(current)
        group['flips'] += int((sign(current) != sign(ref)).sum())
        group['max_drift'] = max(group['max_drift'], float(np.max(np.abs(current-ref))))
    if any(v['max_drift'] > 1e-8 for v in old.values()):
        raise AssertionError(old)
    cost = dict(weights=s.w.size, bindings_bytes=s.c.nbytes, coefficients_bytes=s.w.nbytes,
                usage_bytes=s.usage.nbytes, state=frame.state_bytes, peak=frame.peak_bytes,
                dense=frame.dense, decoded=frame.output_bytes, decode_work=frame.decode_bytes,
                shared_work=frame.decode_shared_bytes, event_bytes=encoder.event.nbytes,
                paid=sum(z['decision']['paid'] for z in lessons), seconds=seconds,
                eval_seconds=inference, ledger_json=len(json.dumps(receipts, separators=(',',':'))))
    return dict(mode=s.mode, lessons=lessons, cost=cost, closure=closure, checkpoint=saved, old=old)


def study(seed: int, save: bool = True) -> dict:
    event, forms = inputs()
    path = DATA/f'weave_banks_{seed}.e9'
    payload = path.read_bytes()
    source = load(payload, version())
    digest = hashlib.sha256(payload).hexdigest()
    encoder = Encoder(source.book, event)
    rules, names = course(seed)
    prompts = ol.questions()
    audit = [history(seed, 1, j, j*2) for j in range(8)]
    exam = [history(seed, 2, j, 12+2*(j % 10)) for j in range(32)]
    witness = [history(seed, 3, j, 2*j) for j in range(8)]
    episodes = [[history(seed, 4+i, j, (j % 6)*2) for j in range(12)] for i in range(16)]
    prefixes = [tuple(e.moves[0, :12].tolist()) for e in audit+exam+witness+sum(episodes, [])]
    if len(set(prefixes)) != len(prefixes):
        raise ValueError('Repeated prefix')
    frame = encoder.encode(exam[0].moves, (0,))
    legacy = [(g, q, body, source.response(frame.base, q, body))
              for g, q, body in questions(seed, source, forms)]
    obj = dict(seed=seed, root=digest, source_bytes=len(payload), names=names, rules=rules,
               base_paid=source.book.base.paid+source.book.base.follow_paid+source.book.paid+source.paid,
               setup=hashlib.sha256((ROOT/'analysis/orbit_plan.md').read_bytes()).hexdigest(),
               results=[])
    for mode in MODES:
        st = Orbit(source, mode)
        r = transfer(st, seed, rules, names, episodes, (audit, exam), encoder, forms,
                     prompts, legacy, digest, witness, save)
        obj['results'].append(r)
        print(seed, mode, r['cost']['paid'], ''.join(row['decision']['action'][0] for row in r['lessons']),
              flush=True)
    if save:
        (DATA/f'orbit_{seed}.json').write_text(json.dumps(obj, separators=(',', ':'), allow_nan=False))
    return obj


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=range(9301, 9333), required=True)
    study(parser.parse_args().seed)
