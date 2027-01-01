"""Transfer prevalence learned from prior lessons only. All live rollouts include their costs."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np

from analysis.sail_summary import paired
from experiments.delta_stream import Check, Curious, DATA, KEYS, TEXT, ROOT, digest, language, lesson, school
from mqr.studies.delta_focus import Focus
from mqr.studies.delta_trust import Adaptive

SEEDS = range(20301,20333)
KINDS = ('reuse','new','mixed','to_new','to_reuse')
ARMS = ('adaptive','focus','novel','guard','cold_adaptive','cold_focus')
OUT = DATA/'delta_trust.json'
PLAN = ROOT/'analysis/delta_trust_plan.md'


def courses(seed: int, kind: str) -> tuple:
    if kind in ('reuse','new','mixed'):
        return school(seed,kind)
    a,b = ('reuse','new') if kind=='to_new' else ('new','reuse')
    names,maps,kinds = school(seed,a)
    _,other,roles = school(seed,b)
    return names,maps[:12]+other[12:],kinds[:12]+roles[12:]


def sequence(check: Check, seed: int, kind: str, arm: str) -> dict:
    names,targets,roles = courses(seed,kind)
    offset = 4 if arm.startswith('cold') else 0
    algo = arm.removeprefix('cold_')
    p = Adaptive() if algo=='adaptive' else Focus() if algo=='focus' else Curious(algo)
    episodes,old,forget = [],[],0.
    for j in range(offset,20):
        v = lesson(p,check,j,names[j],targets[j],seed)
        acc = check.panel(p,names[offset:j+1],targets[offset:j+1])
        if old:
            forget = max(forget,float(np.max(np.array(old)-acc[:-1])))
        old.append(float(acc[-1]))
        episodes.append(dict(v,share=getattr(p.book[names[j]],'share',None),role=roles[j]))
    new = episodes[-16:]
    metrics = {k:np.mean([v[k] for v in new]) for k in
               ('end','online','below','n80','sustain','miss','ms','stop')}
    return dict(total=p.paid,paid=sum(v['paid'] for v in new),early=sum(v['paid'] for v in new[:8]),
                late=sum(v['paid'] for v in new[8:]),late_online=np.mean([v['online'] for v in new[8:]]),
                lessons=episodes,drift=forget,size=sum(p.payload().values()),**metrics)


def run(seed: int) -> tuple:
    check = language(seed)
    # Prefix outcomes must be independent of the later switch.
    trials = {k:{a:sequence(check,seed,k,a) for a in ARMS} for k in KINDS}
    for a in ARMS:
        n = 8 if a.startswith('cold') else 12
        for orig,switch in [('reuse','to_new'),('new','to_reuse')]:
            if len({tuple(r[a]['lessons'][j]['trace'] for j in range(n))
                    for r in (trials[orig],trials[switch])})!=1:
                raise AssertionError('Future course leaked')
    return seed,trials


def main() -> None:
    rows = {}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for seed,t in pool.map(run,SEEDS):
            rows[seed] = t
            print(seed,flush=True)
    summary = {}
    for k in KINDS:
        samples = [r[k] for r in rows.values()]
        avg = {a:{f:np.mean([s[a][f] for s in samples]) for f in samples[0][a] if f!='lessons'}
               for a in ARMS}
        delta = {a:{f:paired([s['adaptive'][f]-s[a][f] for s in samples]) for f in avg[a]}
                 for a in ARMS[1:]}
        confidence = np.mean([[v['share'] for v in s['adaptive']['lessons']] for s in samples],axis=0)
        summary[k] = dict(mean=avg,delta=delta,trust=confidence.tolist())
    OUT.write_text(json.dumps(dict(plan=digest(PLAN),inputs=[digest(TEXT),digest(KEYS)],
                                   rows=rows,summary=summary),allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
