"""E9 seed-level paired estimates. The abrupt switch stays separate from the main effect."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'analysis/results'
METRICS = ('fixed', 'identity', 'moment', 'shuffle')
PHASES = {'early':slice(0,8), 'middle':slice(8,16), 'late':slice(16,24),
          'shift':slice(24,32), 'stable':slice(0,24), 'all':slice(None)}
PAIRS = ('fixed-identity','fixed-shuffle','fixed-moment','moment-identity',
         'active-active_plain','watch-active','watch-active_plain','active-fixed')


def unpack(raw: str) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(raw), dtype=np.uint8))
    if len(bits) != 128:
        raise ValueError('Incomplete exam')
    return 2*bits.astype(int)-1


def wait(scores: np.ndarray, payments: list, threshold: float) -> tuple:
    ok = np.flatnonzero(scores >= threshold)
    return (int(sum(payments[:ok[0]])), 1) if len(ok) else (32, 0)


def old(rows: list, final: list) -> float:
    a, b = np.array(final)[:, None] & np.array([8, 4, 2, 1]), []
    for (i,j,code), _, pred in rows:
        mask = (code >> (2*(a[:,i]>0)+(a[:,j]>0))) & 1
        hit = (unpack(pred)>0) == mask
        b.append(.5*(hit[mask == 0].mean()+hit[mask == 1].mean()))
    return float(np.mean(b))


def lesson(x: dict, y: np.ndarray, yt: np.ndarray, latent: np.ndarray, original: str) -> dict:
    trace, d = x['trace'], x['decision']
    n = [t['n'] for t in trace]
    exams = np.array([unpack(v) for v in x['curve']])
    curve = np.mean(exams == y, axis=1)
    if curve[0] != .5 or n[-1] != 8 or not 1 <= n[0] <= 4:
        raise ArithmeticError('Wrong pre-test or verification size')
    unknown = ~np.isin(latent, [k for t in trace[:2] for k, v in zip(t['pred'], t['y']) if v])
    score = [float(np.mean(unpack(v) == yt)) for v in x['end']]
    accepted = d['action'] == 'add'
    hit = accepted and min(score[:2]) >= .90
    n80, r80 = wait(curve, n, .80)
    n90, r90 = wait(curve, n, .90)
    return dict(paid=d['paid'], validation=n[-1], after_two=curve[2], after_two_cost=sum(n[:2]),
                after_one=curve[1], after_three=curve[3], after_four=curve[4], candidate=curve[5],
                unbought=float(np.mean(exams[2, unknown] == y[unknown])), unbought_n=unknown.sum(),
                original=float(np.mean(unpack(original) == yt)), n80=n80, r80=r80, n90=n90, r90=r90,
                release=float(np.mean(unpack(x['release']) == y)), end=score[0], paraphrase=score[1],
                unseen=score[2], qualified=hit, accepted=accepted, qualifying_all=hit and score[2]>=.9,
                reset=d['reset'], strong=x['strong'], drift=d['drift'], step=d['step'],
                fit_steps=sum(t['step'] > 1e-12 for t in trace),
                fit_distance=sum(t['step'] for t in trace), late_miss=accepted and not hit)


def episodes(data: dict, run: dict) -> tuple[dict, dict]:
    yi = np.array(data['tables'])
    ys = yi[:,data['process']]
    yt = yi[:,data['final']]
    seq = [lesson(x, y, z, data['process_pred'], orig)
           for x,y,z,orig in zip(run['lessons'],ys,yt,data['original'],strict=True)]
    scores = {k:np.array([s[k] for s in seq], dtype=float) for k in seq[0]}
    steps = [x['trace'] for x in run['lessons']]
    for key in ('a', 'b', 'axis', 'branch'):
        arr = np.array([[s[key] for s in tr] for tr in steps])
        if key == 'a':
            true_bits = np.asarray(data['prefixes'])[:,:,:,:2]
            cols = np.concatenate([true_bits>=50, true_bits%10>=5], axis=3).astype(int)
            correct = arr == yi[np.arange(32)[:,None,None],cols @ [8,4,2,1]]
        elif key == 'b':
            answer = arr
        elif key == 'axis':
            axis = arr
        else:
            secondary = np.take_along_axis(cols, (2*axis[:,:,None]+arr)[...,None],-1)[...,0]
            follow = answer == 2*secondary-1
    scores.update(online=correct.mean((1,2)), follow=follow.mean((1,2)), both=(correct & follow).mean((1,2)))
    phases = {name:{k:float(a[sl].mean()) for k,a in scores.items()} for name,sl in PHASES.items()}
    for name,sl in PHASES.items():
        phases[name]['held'] = float(scores['qualified'][sl].all())
        phases[name]['strict'] = float(scores['qualifying_all'][sl].all())
    baseline = old(data['before']['novel'], data['final'])
    end = old(run['old_rewrites'], data['final'])
    extra = {**run['cost'], 'seconds':run['seconds'], 'old_pre':baseline, 'old_end':end,
             'old_loss':baseline-end, 'old_prompts':run['protected'],
             'max_drift':float(scores['drift'].max()), 'prefix':data['base_paid'],
             'total':run['cost']['paid']+data['base_paid']}
    return phases, extra


def interval(v: np.ndarray, draws: np.ndarray) -> list:
    return [float(v.mean()), *np.quantile(v[draws].mean(1), [.025, .975]).tolist()]


def summarize(data: list) -> dict:
    names = [r['mode'] for r in data[0]['results']]
    results, aux = {}, {}
    for k, mode in enumerate(names):
        recs, extra = [], []
        for d in data:
            r = d['results'][k]
            if r['mode'] != mode:
                raise ValueError('Mode order')
            block, stats = episodes(d, r)
            recs.append(block)
            extra.append(stats)
        results[mode] = {p:{key:np.array([x[p][key] for x in recs])
                            for key in recs[0][p]} for p in PHASES}
        aux[mode] = {key:float(np.mean([x[key] for x in extra])) for key in extra[0]}
    means = {mode:{p:{k:float(v.mean()) for k,v in record.items()} for p,record in blocks.items()}
             for mode,blocks in results.items()}
    ids = np.random.default_rng(9181).integers(len(data), size=(10000,len(data)))
    differences, change = {}, {}
    for contrast in PAIRS:
        a, b = contrast.split('-')
        differences[contrast] = {p:{k:interval(v-results[b][p][k],ids)
                                    for k,v in r.items()} for p,r in results[a].items()}
    for mode in names:
        r = results[mode]
        change[mode] = {k:interval(v-r['early'][k], ids) for k,v in r['late'].items()}
    return dict(seeds=[d['seed'] for d in data], means=means, costs=aux,
                minus=differences, late_minus_early=change)


def archive(verify: bool = False) -> None:
    seeds = list(range(9101,9133))
    gz, dest = OUT/'weave_main.json.gz', OUT/'weave_summary.json'
    if verify:
        raw = gz.read_bytes()
        data = json.loads(gzip.decompress(raw))
    else:
        data = [json.loads((ROOT/'.external'/f'weave_main_{s}.json').read_text()) for s in seeds]
        raw = gzip.compress(json.dumps(data,separators=(',',':'),allow_nan=False).encode(),mtime=0)
    summary = summarize(data)
    if summary['seeds'] != seeds:
        raise ValueError('Wrong cohort')
    summary['sha256'] = hashlib.sha256(raw).hexdigest()
    if verify:
        if summary != json.loads(dest.read_text()):
            raise ValueError('Published summary differs')
    else:
        gz.write_bytes(raw)
        dest.write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    for mode, r in summary['means'].items():
        print(mode, *(round(r['late'][k],4) for k in 'after_two n80 n90 qualified end paid'.split()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    archive(parser.parse_args().verify)
