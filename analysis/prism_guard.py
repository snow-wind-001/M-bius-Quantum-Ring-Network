"""Paired analysis of acquisition, old behavior drift and held wording generalization."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analysis.prism_guard_verify import load
from experiments.prism_guard import (
    ARMS,CLOCK,DATA,FIELDS,META,N,SEEDS,STATUS,WORLDS,c,environment,
)

OUTPUT = DATA.with_name('prism_guard_score.json')
PAIRS = (
    ('soft24','free24'), ('soft24','cold_soft24'), ('free24','cold_free24'),
    ('cold_soft24','cold_free24'), ('soft24','nearest24'), ('soft24','exact36'),
    ('soft24','hard24'), ('soft36','free36'), ('soft36','hard36'),
    ('soft36','exact36'), ('soft36','address36'), ('soft36','nearest36'),
    ('hard36','free36'),
)


def per_person(x: dict, s: np.ndarray, changed: np.ndarray, checks: np.ndarray) -> dict:
    """Expect [student,lesson] fields and [student,time,task,kind] exam observations."""
    n = np.arange(36)
    received = x['status']==0
    tot = x['paid'].sum(1)
    params = np.maximum(1,tot)
    scores = s/np.array([N,4*N])
    flips = changed/np.array([N,4*N])
    index = n[:,None] >= n[None,:]
    after = scores[:,n,n]
    final = scores[:,-1,:-1]
    worst = np.where(index[None,:,:,None],scores,1.).min(1)[:,:-1]
    decline = after[:,:-1]-worst
    max_flip = flips.max(1)[:,:-1]
    ok = received[:,:-1]
    fresh = [i for i in range(42) if i%7 != 6]
    old = [i for i in range(42) if i%7 == 6]
    hits = np.unpackbits(checks[:,:,2],axis=-1).sum(-1)
    assert np.array_equal(hits[:,fresh],x['hits'])
    out = dict(bill=tot,first=x['first'].mean(1),stable=x['stable'].mean(1),
               online=x['hits'].mean(1)/32,visit=hits[:,old].mean(1)/32,
               frozen=(~received).sum(1),covered=received.mean(1),
               rejected_rank=(x['status']==1).sum(1),rejected_span=(x['status']==2).sum(1),
               rejected_gain=(x['status']==3).sum(1),step=x['norm'].sum(1)/params,
               total_norm=x['norm'].sum(1),state_norm=x['norm_W'][:,-1],
               max_gain=x['gain'].max(1),old_energy=x['energy'].sum(1),
               reference_energy=x['plain_energy'].sum(1),not_reached=(x['first']==33).sum(1),
               missed=(after[:,:,0]<.8).sum(1),zero=(x['zero']>=.8).sum(1))
    for k,name in enumerate(('original','reword')):
        out[name+'_exit'] = after[:,:,k].mean(1)
        out[name+'_old'] = final[:,:,k].mean(1)
        out[name+'_drop'] = decline[:,:,k].mean(1)
        out[name+'_flip'] = max_flip[:,:,k].mean(1)
        out[name+'_admitted_drop'] = (ok*decline[:,:,k]).sum(1)/np.maximum(1,ok.sum(1))
    for section,label in enumerate(('early','middle','late')):
        subset = slice(section*12,(section+1)*12)
        out[label+'_fee'] = x['paid'][:,subset].mean(1)
        out[label+'_first'] = x['first'][:,subset].mean(1)
        out[label+'_admitted'] = received[:,subset].mean(1)
        out[label+'_exit'] = after[:,subset,0].mean(1)
        out[label+'_online'] = x['hits'][:,subset].mean(1)/32
    return out


def intervals(diff: dict, weight: np.ndarray) -> dict:
    values = np.stack(list(diff.values()),1)
    bounds = np.percentile(weight@values,[2.5,97.5],axis=0)
    return dict(zip(diff,np.vstack((values.mean(0),bounds)).T.tolist()))


def conflicts(world: str, data: np.ndarray, fields: np.ndarray) -> dict:
    """Inspect post-update scores on old tasks that share both hard channel guesses."""
    key = c.load()
    results = {}
    selected = {'alias': [],'opposite': [],'close': []}
    for i,seed in enumerate(SEEDS):
        examples = [(q,w) for q,w,old,_ in environment(seed,world) if not old]
        for j,(q,t) in enumerate(examples):
            for k,(r,s) in enumerate(examples[:j]):
                if np.array_equal(key[list(q)],key[list(r)]):
                    selected['alias'].append((i,j,k))
                    if t@s<0:
                        selected['opposite'].append((i,j,k))
            if fields[i,j,FIELDS.index('active_cosine')]>=.9:
                selected['close'].append((i,j))
    for name,ix in selected.items():
        results[name] = dict(n=len(ix),students=len({row[0] for row in ix}))
        if name=='close' or not ix:
            continue
        i,j,k = np.array(ix).T
        for z,arm in enumerate(ARMS):
            before = data[i,z,j-1,k,0].astype(float)/N
            after = data[i,z,j,k,0].astype(float)/N
            acquired = data[i,z,j,j,0].astype(float)/N
            results[name][arm] = dict(before=before.mean(),after=after.mean(),
                                       hurt=np.maximum(0.,before-after).mean(),new=acquired.mean())
    return results


def main() -> None:
    p = load()
    clocks = json.loads(CLOCK.read_bytes())
    out = dict(hash={path.name:sha256(path.read_bytes()).hexdigest()
                     for path in (Path(__file__),META,CLOCK)})
    sample = np.random.default_rng(331933).integers(32,size=(10000,32))
    weights = np.stack([np.bincount(row,minlength=32) for row in sample])/32
    for wi,world in enumerate(WORLDS):
        groups,summary,paired = {},{},{}
        for mi,arm in enumerate(ARMS):
            fields = {key:p['fields'][:,wi,mi,:,j] for j,key in enumerate(FIELDS)}
            fields['zero'] = p['curves'][:,wi,mi,:,0] / N
            curve = p['curves'][:,wi,mi]/N
            avail = np.arange(33)[None,None,:] <= fields['paid'][:,:,None]
            passes = curve>=.8
            stable = np.minimum.accumulate((passes | ~avail)[:,:,::-1],axis=2)[:,:,::-1]&avail
            for mask,name in ((passes,'first'),(stable,'stable')):
                assert np.array_equal(np.where(mask.any(2),mask.argmax(2),33),fields[name])
            assert np.array_equal(fields['paid'],fields['accepted'])
            x = per_person(fields,p['scores'][:,wi,mi],p['flips'][:,wi,mi],p['mask'][:,wi,mi])
            groups[arm] = x
            summary[arm] = dict(mean={k:float(v.mean()) for k,v in x.items()},
                                totals={k:int(x[k].sum()) for k in
                                        ('rejected_rank','rejected_span','rejected_gain',
                                         'frozen','not_reached','missed','zero','bill')},
                                timings_ms=clocks['ms_offer_settle_switch'][wi][mi])
            print(world,arm,*(round(x[k].mean(),4) for k in ('bill','first','original_exit',
                  'original_old','original_drop','reword_old','online','frozen')))
        for a,b in PAIRS:
            paired[a+'-'+b] = intervals({k:v-groups[b][k] for k,v in groups[a].items()},weights)
        interaction = {k:groups['soft24'][k]-groups['free24'][k]-
                       groups['cold_soft24'][k]+groups['cold_free24'][k] for k in groups['soft24']}
        out[world] = dict(summary=summary, paired=paired, interaction=intervals(interaction,weights),
                          conflict=conflicts(world,p['scores'][:,wi],p['fields'][:,wi,0]))
    if OUTPUT.exists():
        assert json.loads(OUTPUT.read_bytes())==out
    else:
        with OUTPUT.open('x') as f:
            json.dump(out,f,separators=(',',':'),allow_nan=False)


if __name__=='__main__':
    main()
