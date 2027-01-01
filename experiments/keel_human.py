"""E16 real human ratings, paired chronology and aggregate-only output."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.jetty_life import (BASE, ARCHIVE, ROOT, SOURCE, bootstrap, continuation,
                                    embedding, interval, partitions, popularity, source, spacing)
from experiments.keel_ratings import CACHE, OUT as TITLE
from mqr.studies.harbor_natural import checked, diagonal
from mqr.studies.keel_human import LowerBound, Personalized

OUT = ROOT/'analysis/results/keel_human.json'
PLANS = {
    'plan':'276d425ec610333b131889960d2489abf79ba33590e3962735fedbf7c8d1f38a',
    'protocol':'890b11c72793d2d032b532ac9903ddf9938baa6c2e67ac3c6f2eb19b52fdee68',
    'transfer':'4ff23f6134862300e01d9888c0c3e6f4cb09ae7064476949a27f188399212dc9',
}
ARMS = ('active','uniform','first','random','full','frozen','decay','lifetime',
        'free','no_title','no_title_match','bias','fresh_match','fresh_full')
SEED = 16164


@dataclass
class Cohort:
    """Exposures, immutable blind tests and historical paid-only anchor indices."""
    initial: np.ndarray
    paid: np.ndarray
    anchors: np.ndarray
    old: np.ndarray
    offers: np.ndarray
    exam: np.ndarray
    prior: np.ndarray


def regular(n: int, k: int) -> np.ndarray:
    """Continuously distributed binary mask with k purchases per six exposures."""
    checked(0<=k<=6,'six opportunities')
    mask = np.arange(49)*k//6
    return np.broadcast_to(np.diff(mask).astype(bool),(n,48))


def features(old: np.ndarray, genre: np.ndarray) -> tuple:
    file = json.loads(TITLE.read_text())
    checked(sha256(CACHE.read_bytes()).hexdigest()==file['sha256'],'title digest')
    with np.load(CACHE,allow_pickle=False) as z:
        title = z['title']
    _,prior,_,counts = popularity(old,len(genre),10)
    x = embedding(old,genre,prior,counts)
    titled = np.column_stack((x[:,:-8], .5*title, x[:,-8:]))
    return prior,counts,titled,x


def build(users: list, prior: np.ndarray) -> tuple[Cohort,list]:
    selected = []
    lengths = np.zeros(8,dtype=np.int64)
    for u in users:
        history,episodes = continuation(u,14)
        if len(episodes)>6:
            lengths[:len(episodes)-6] += 1
        if len(episodes)==14:
            selected.append((history,episodes))
    warm = np.array([s[0] for s in selected])
    rest = np.array([s[1] for s in selected])
    n = len(warm)
    early = np.concatenate((warm[:,:,:8].reshape(n,-1,4),rest[:,:6,:6].reshape(n,-1,4)),1)
    paid = np.r_[np.tile(spacing(8),6),np.tile(spacing(6),6),np.ones(36,bool)]
    anchors = np.r_[[8*j+np.flatnonzero(paid[8*j:8*j+8])[0] for j in range(12)],96+6*np.arange(6)]
    checked(paid.sum()==120 and paid[anchors].all(),'warm charges')
    seen = early[:,anchors]
    old = np.concatenate((warm[:,:,8:],rest[:,:6,6:]),1)
    new = rest[:,6:]
    all_rows = np.concatenate((warm.reshape(n,-1,4),rest.reshape(n,-1,4)),1)
    checked(np.all(np.diff(all_rows[:,:,3])>=0) and
            np.all(warm[:,:,7,3]<warm[:,:,8,3]) and np.all(rest[:,:,5,3]<rest[:,:,6,3]) and
            np.all(warm[:,1:,0,3]>warm[:,:-1,-1,3]) and np.all(rest[:,1:,0,3]>rest[:,:-1,-1,3])
            and np.all(rest[:,0,0,3]>warm[:,-1,-1,3]),'outcome boundary')
    return Cohort(early,paid,seen,old.reshape(n,-1,4),new[:,:,:6].reshape(n,-1,4),
                  new[:,:,6:],prior),lengths.tolist()


def blank(n: int, x: np.ndarray, counts: np.ndarray, bias: bool = False) -> Personalized:
    variances = np.r_[diagonal(x.shape[1],BASE),BASE[3]]
    if bias:
        variances[1:] = 0.
    z = np.column_stack((x,np.full(len(x),.5)))
    moment = z.T @ (z*(counts/counts.sum())[:,None])
    return Personalized(n,variances,moment)


def observe(model: Personalized, x: np.ndarray, prior: np.ndarray, row: np.ndarray,
            policy: str, forced: np.ndarray | None, protected: bool, fake: bool = False) -> tuple:
    """The learner cannot request unobserved scores outside its current paid mask."""
    film = row[:,1]
    take = model.request(x[film],row[:,3],prior[film],policy,forced)
    labels = np.zeros(int(take.sum())) if fake else (row[take,2]>=4).astype(float)
    stats = model.settle(labels,protected)
    return take,stats


def warm(model: Personalized, data: Cohort, x: np.ndarray, budget: int = 120,
         guard: bool = True) -> None:
    n = len(data.initial)
    mask = data.paid & (data.paid.cumsum()>120-budget)
    checked(mask.sum()==budget,'history size')
    if budget:
        for j in range(np.flatnonzero(mask)[0],len(mask)):
            observe(model,x,data.prior,data.initial[:,j],'replay',np.full(n,mask[j]),False)
    if guard:
        checked(budget==120,'protection without paid anchors')
        a = data.anchors[:,:,1]
        model.anchors = LowerBound.register(model.live,x[a],data.prior[a])


def predict(s: Personalized, x: np.ndarray, prior: np.ndarray, r: np.ndarray, old=False) -> tuple:
    i = r[:,:,1]
    p = s.predict(x[i],r[:,:,3],prior[i],old)
    y = r[:,:,2]>=4
    return ((p-y)**2).mean(1),((p>=.5)==y).mean(1),p>=.5


def schedule(s: Personalized, x: np.ndarray, data: Cohort, policy: str,
             mask: np.ndarray | None) -> np.ndarray:
    """Commit without any new labels, so even co-timestamped feedback is unavailable."""
    shadow = deepcopy(s)
    shadow.anchors = None
    visible = data.offers.copy()
    visible[:,:,2] = -1
    choices = []
    for j,r in enumerate(visible.transpose(1,0,2)):
        forced = None if mask is None else mask[:,j]
        take,_ = observe(shadow,x,data.prior,r,policy,forced,False,True)
        choices.append(take)
    return np.stack(choices,1)


def run(name: str, state: Personalized, x: np.ndarray, data: Cohort, weights: np.ndarray,
        matched: np.ndarray | None = None) -> tuple:
    s = deepcopy(state)
    n = len(data.initial)
    policy = {'no_title':'active','fresh_full':'full'}.get(name,name)
    protected = name not in ('fresh_match','fresh_full','free')
    if name=='random':
        bits = np.random.default_rng(SEED).random((n,24))<.5
        matched = np.stack((bits,~bits),2).reshape(n,48)
    if matched is not None:
        policy = 'replay'
    start = perf_counter()
    masks = schedule(s,x,data,policy,matched)
    dry_ms = 1000*(perf_counter()-start)
    if policy in ('active','lifetime','uniform','first') or name=='random':
        checked((masks.reshape(n,24,2).sum(2)==1).all(),'paired budget')
    old,acc0,first = predict(s,x,data.prior,data.old,True)
    series,phases = [],[]
    calls = []
    update = predict_s = 0.
    for j,r in enumerate(data.offers.transpose(1,0,2)):
        start = perf_counter()
        take,stats = observe(s,x,data.prior,r,policy,None if matched is None else matched[:,j],
                             protected)
        update += perf_counter()-start
        checked(np.array_equal(take,masks[:,j]),'selection depended on a rating')
        calls.append(stats)
        if j%6!=5:
            continue
        t = j//6
        start = perf_counter()
        new,acc,_ = predict(s,x,data.prior,data.exam[:,t])
        predict_s += perf_counter()-start
        seen,acc1,choice = predict(s,x,data.prior,data.old,True)
        costs = masks[:,j-5:j+1].sum(1)
        series.append(dict(brier=new,accuracy=acc,old_brier=seen-old,old_acc=acc0-acc1,
                           flip=(choice!=first).mean(1),paid=costs))
        phases.append(dict(phase=19+t,brier=float(new.mean()),accuracy=float(acc.mean()),
                           old_delta=float((seen-old).mean()),paid=int(costs.sum()),
                           paid_so_far=int(masks[:,:j+1].sum())))
    v = {key:np.stack([u[key] for u in series],1) for key in series[0]}
    values = {k:a.mean(1) for k,a in v.items()}
    values.update({'max_'+k:np.maximum(0.,v[k].max(1)) for k in ('old_brier','old_acc','flip')})
    values['paid'] = v['paid'].sum(1)
    totals = {k:sum(step[k] for step in calls) for k in calls[0]}
    start_paid = 0 if name.startswith('fresh') else 120*n
    costs = start_paid + int(masks.sum())
    answer = dict(scores={k:interval(v,weights) for k,v in values.items()},series=phases,
                  old_initial=float(old.mean()),old_accuracy=float(acc0.mean()),
                  charges=costs,with_shared=386655+costs,cold=start_paid,
                  per_person_bytes=s.nbytes(),totals=totals,predict_ms=1000*predict_s,
                  update_ms=1000*update,dry_ms=dry_ms,
                  first_ratio=float(masks[:,::2].mean()),
                  anchors=int(s.anchors.selected.sum()) if s.anchors else 0)
    return answer,values,masks


def simultaneous(y: np.ndarray, index: int, weights: np.ndarray) -> dict:
    """One-sided max-centered bootstrap bounds, simultaneous across all models in y."""
    diffs = y-y[:,index:index+1]
    avg = diffs.mean(0)
    draws = weights @ diffs
    radius = float(np.quantile((draws-avg).max(1),.95))
    uppers = avg+radius
    uppers[index] = 0.
    feasible = (uppers<.002).reshape(-1,7)
    return dict(brier_delta=avg.reshape(-1,7).tolist(),upper=uppers.reshape(-1,7).tolist(),
                radius=radius,
                minimum=[8*int(r.argmax()) if r.any() else None for r in feasible])


def transfer(empty: Personalized, x: np.ndarray, data: Cohort, weights: np.ndarray) -> dict:
    n = len(data.initial)
    scores = []
    tic = perf_counter()
    for prior in range(0,121,24):
        root = deepcopy(empty)
        warm(root,data,x,prior,False)
        for k in range(7):
            s = deepcopy(root)
            mask = regular(n,k)
            vals = []
            for j,r in enumerate(data.offers.transpose(1,0,2)):
                if mask[0,j]:
                    observe(s,x,data.prior,r,'replay',mask[:,j],False)
                if j%6==5:
                    brier,_,_ = predict(s,x,data.prior,data.exam[:,j//6])
                    vals.append(brier)
            scores.append(np.mean(vals,0))
    y = np.stack(scores,axis=1)
    return dict(prior=list(range(0,121,24)),new=list(range(0,49,8)),
                mean_brier=y.mean(0).reshape(6,7).tolist(),
                minus_fresh_full=simultaneous(y,6,weights),
                minus_carry_full=simultaneous(y,41,weights),elapsed_s=perf_counter()-tic)


def main() -> None:
    for name,lock in PLANS.items():
        f = ROOT/f'analysis/keel_human_{name}.md'
        checked(sha256(f.read_bytes()).hexdigest()==lock,'fixed protocol')
    r,g = source()
    old,_,people = partitions(r)
    prior,counts,x,raw = features(old,g)
    data,lengths = build(people,prior)
    n = len(data.initial)
    checked(n==237,'availability')
    weights = bootstrap(n)
    empty = blank(n,x,counts)
    root = deepcopy(empty)
    warm(root,data,x)
    plain = blank(n,raw,counts)
    warm(plain,data,raw)
    bias = blank(n,raw,counts,True)
    warm(bias,data,raw)
    outcomes,vectors,masks = {},{},{}
    for name in ARMS:
        student = (bias if name=='bias' else empty if name.startswith('fresh') else
                   plain if name.startswith('no_title') else root)
        features_x = raw if name.startswith('no_title') or name=='bias' else x
        replay = masks['active'] if name in ('bias','no_title_match','fresh_match','free') else None
        result,v,m = run(name,student,features_x,data,weights,replay)
        outcomes[name],vectors[name],masks[name] = result,v,m
        print(name,result['totals']['asked'],v['brier'].mean(),v['max_old_brier'].mean(),flush=True)
    diffs = {name:{k:interval(v-vectors[name][k],weights) for k,v in vectors['active'].items()}
             for name in ARMS[1:]}
    passed = diffs['full']['brier'][2]<.002 and diffs['uniform']['brier'][2]<0 and (
        diffs['full']['max_old_brier'][2]<.002)
    table = transfer(empty,x,data,weights)
    print(table['mean_brier'],table['minus_fresh_full']['minimum'],table['minus_carry_full']['minimum'])
    out = dict(people=n,available=lengths,shared=386655,old_targets=n*72,new_targets=n*32,
               plans=PLANS,archive=ARCHIVE,origin=SOURCE,bootstrap=[18154,5000],
               title=json.loads(TITLE.read_text()),arms=outcomes,active_minus=diffs,passed=passed,
               transfer=table,
               scripts={str(p.resolve().relative_to(ROOT)):sha256(p.read_bytes()).hexdigest()
                        for p in (Path(__file__),ROOT/'mqr/studies/keel_human.py',
                                  ROOT/'experiments/keel_ratings.py',ROOT/'experiments/jetty_life.py',
                                  ROOT/'experiments/buoy_natural.py',ROOT/'experiments/harbor_natural.py')})
    OUT.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
