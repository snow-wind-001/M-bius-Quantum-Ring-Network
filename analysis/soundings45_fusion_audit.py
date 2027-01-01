"""E45 fusion audit. Replay receipts and rescore without the learner, models or teacher."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import time

import numpy as np

from analysis.strait41_alias_audit import DATA, curriculum, estimates
from analysis.strait41_audit import L, R, TIMES, check, decisions, replay
from analysis.tide43_switch_audit import board
from experiments.berth_text import SPACE

LOGS = DATA/'soundings45_fusion_games'
OUT = DATA/'soundings45_fusion_audit.json'
SEEDS = range(45201,45219)
MODES = ('hard','reset','alias','both')
CONTRASTS = dict(semantic=('both','alias'), history=('both','reset'), hard=('both','hard'),
                 soft=('alias','hard'), name=('alias','reset'))
N = 43200
PASS = 34560


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def near(x, y, reason: str) -> float:
    a,b = np.asarray(x),np.asarray(y)
    check(a.shape==b.shape,reason)
    err = float(np.abs(a-b).max())
    check(err<1.e-10,reason)
    return err


def panel(keys: dict) -> tuple:
    """Rebuild all signed teacher labels, menus and frame differences from integer maps."""
    for name,h in keys.items():
        if name not in ('engine','weights'):
            check(digest((DATA.parents[1] if '/' in name else DATA)/name)==h,'changed '+name)
    sources = json.loads((DATA/'soundings45_score.json').read_bytes())['sources']
    held = set()
    for name,index in (('exam',9600), ('online',9840)):
        f = DATA/f'soundings45_{name}.json'
        check(digest(f)==sources[f.name],'changed panel')
        raw = json.loads(f.read_bytes())
        check(all(raw['inputs'][k]==keys[k] for k in ('engine','weights')), 'teacher')
        rows = raw['panels']
        starts,states,_ = replay(rows,range(index,index+120))
        check(not held.intersection(starts|states),'panel overlap')
        held.update(starts|states)
    pts = np.array([r['points'] for r in rows])
    maps = np.array([r['ownership'] for r in rows])
    f = DATA/'soundings45_score.npz'
    check(digest(f)==sources[f.name],'changed grids')
    labels = {}
    with np.load(f,allow_pickle=False) as z:
        fields = z['online_more_scores']
        x = np.stack([estimates(fields,pts,0,s) for s in range(3)],axis=-1).reshape(360,16,9)
        delta = (x[:,R]-x[:,L]).reshape(N,9)
        tie = (pts[:,R]<pts[:,L]).ravel()
        for sign,name in ((1,'online_more_correct'),(-1,'online_more_white_correct')):
            labels[sign] = decisions(sign*maps,pts,True)[0].reshape(9,N)
            matches = picks(sign*delta.T,tie)==labels[sign]
            np.testing.assert_array_equal(matches.reshape(9,120,360).sum(2),z[name])
    check((labels[1]==labels[-1]).sum()==2,'teacher ties')
    return held,delta,tie,labels


def schedule(seed: int) -> list:
    """Regenerate the examiner-only target and the three observed texts per stratum."""
    raw = json.loads((DATA/'berth_text.json').read_bytes())['scores']
    def gap(word):
        a,b,_ = sorted(raw[word],reverse=True)
        return a-b
    words = [sorted(group,key=gap)[seed%2] for group in SPACE]
    names = random.Random(f'alias/{seed}').sample(('青','橙','紫'),3)
    side = random.Random(f'side42/{seed}')
    return [(j,side.choice((1,-1)),names[j//3],words[j%3],np.array(raw[words[j%3]]))
            for j,*_ in curriculum(seed)]


def bound(h: int) -> float:
    """Maximum ratio between sign-averaged likelihoods for h receipts."""
    check(h>=1,'positive number of replies')
    a,b = .03,.97
    i,j = h//2,(h+1)//2
    return (a**h+b**h)/(a**i*b**j+a**j*b**i)


def likelihood(z: np.ndarray) -> np.ndarray:
    return .03+.94/(1.+np.exp(-12.*np.concatenate([z,-z],axis=-1)))


def normalize(p: np.ndarray) -> np.ndarray:
    return p/p.sum()


def axes(p: np.ndarray) -> tuple:
    z = p.reshape(2,3,3)
    return z.sum((0,2)),z.sum((0,1)),z.sum((1,2))


def product(p: np.ndarray) -> np.ndarray:
    """Projection to independent axes. Preserve all three marginal distributions."""
    t,s,y = axes(p)
    return np.einsum('i,j,k->kij',t,s,y).ravel()


def signed(p: np.ndarray) -> np.ndarray:
    return p[...,:9]-p[...,9:]


def picks(gap: np.ndarray, tie: np.ndarray) -> np.ndarray:
    return (gap>1.e-12) | ((abs(gap)<=1.e-12)&tie)


def prices(d: np.ndarray, p: np.ndarray, tie: np.ndarray) -> np.ndarray:
    """Independent value via differences in predicted hit rates and expected KL."""
    q = likelihood(d)
    avg = (q@p)[:,None]
    info = (q*np.log(q/avg)+(1-q)*np.log((1-q)/(1-avg)))@p
    old = picks(d@signed(p),tie)
    value = .02*np.maximum(info,0.)
    for reply in (q,1.-q):
        mass = reply*p
        weight = mass.sum(1,keepdims=True)
        new = picks(signed(mass/weight)@d.T,tie)
        change = (new.astype(float)-old)*(2*(mass@q.T)-weight)
        np.fill_diagonal(change,0.)
        value += change.sum(1)/(len(d)-1)
    return value


def posterior(start: np.ndarray, cards: list | np.ndarray) -> np.ndarray:
    """Multiply likelihoods only once for the entire prefix. No intermediate projections."""
    return normalize(start*likelihood(np.asarray(cards)).prod(0)) if len(cards) else start


def start_of(mode: str, visible: tuple, memory: dict) -> np.ndarray:
    key,text,scores = visible
    t = np.full(3,1./3)
    s = np.eye(3)[scores.argmax()] if mode=='hard' else normalize(np.exp(scores-scores.max()))
    if mode!='reset' and key in memory:
        t = .95*memory[key]+.05*t
    if mode=='both' and text in memory:
        s = .95*memory[text]+.05*s
    return np.kron([.5,.5],np.kron(t,s))


def recognize(p: np.ndarray, j: int, sign: int) -> list:
    def correct(x,k):
        return x[k]>np.delete(x,k).max()+1.e-10
    t,s,y = axes(p)
    return [correct(t,j//3),correct(s,j%3),correct(y,int(sign<0)),correct(p,j+9*int(sign<0))]


def check_bound(start: np.ndarray, post: np.ndarray, h: int) -> None:
    """Time, scope and joint time/scope events each inherit the same odds bound."""
    def groups(p):
        t,s,_ = axes(p)
        return np.r_[t,s,p[:9]+p[9:]]
    x,y = groups(start),groups(post)
    check(np.all(y*(1.-x)<=bound(h)*x*(1.-y)+1.e-10),'posterior exceeds evidence bound')
    check(np.all(x*(1.-y)<=bound(h)*y*(1.-x)+1.e-10),'posterior below evidence bound')
    if h==1:
        near(x,y,'first answer changed meaning')
        check(post.max()<=.97*x[6:].max()+1.e-10,'invalid single answer stop')


def publish(rows: list) -> tuple:
    """Independent complex-coordinate implementation of the six impulse responses."""
    angles = np.arange(1,6,2)*math.pi/6
    rot = np.exp(1j*angles)
    out = []
    for i in range(0,len(rows),6):
        values = rows[i:i+6]
        h = np.zeros((3,23),complex)
        for value in values:
            h = rot[:,None]*h+value/math.sqrt(3)
        for age in reversed(range(len(values))):
            out.append(((rot.conj()**age)@h).real/math.sqrt(3))
    err = near(out,rows,'lost archived packet')
    out = np.array(out)
    near((out[:,:9]*out[:,13:22]).sum(1),out[:,22],'archived margin')
    return out[:,:9],err


def moves(g: dict, j: int, base: np.ndarray, tally: Counter, review: bool) -> tuple:
    """Select the point using only the prefix. Consume the answer after matching the move."""
    cards,path = [],[base]
    for k,e in enumerate(g['events']):
        x,pts = np.asarray(e['x']),np.asarray(e['points'])
        check(x.shape==(16,9) and np.abs(x).max()<=2.+1.e-12,'invalid grid')
        d,tie = x[R]-x[L],pts[R]<pts[L]
        p = path[-1]
        fee = not review and k<4 and (not k or round(float(p.max()),12)<.80)
        a,v = 0,0.
        if fee:
            score = prices(d,p,tie)
            a = int(score.round(10).argmax())
            v = score[a]
        w = base if review else signed(p)
        act = int(picks(d[a]@w,tie[a]))
        check(e['ij']==[L[a],R[a]] and e['act']==act and e['buy'] is fee
              and g['history'][TIMES[k]]==pts[(L[a],R[a])[act]],'pre-reply action')
        near(e['gain'],v,'pre-reply price')
        calls = (1+int(j>=3)) if fee or review else 0
        check(e['calls']==calls and (e['bit'] in (0,1) if calls else e['bit'] is None),
              'receipt mismatch')
        tally['calls'] += calls
        if not fee:
            check(e['change'] is None,'unpaid update')
            tally['review' if review else 'skipped'] += 1
            if review:
                tally['review_correct'] += int(e['bit']==act)
            continue
        check(k==len(cards),'charge after stop')
        cards.append((2*e['bit']-1)*d[a])
        post = posterior(base,cards)
        check_bound(base,post,k+1)
        near(e['change'],[np.linalg.norm(post-p),1.,0],'incorrect update')
        path.append(post)
        tally['paid'] += 1
        tally['paid_correct'] += int(e['bit']==act)
    return np.asarray(path),cards


def student(seed: int, mode: str, log: dict, cases: tuple, cache: dict) -> tuple:
    """Reconstruct the nine lessons and every old prediction using a direct table."""
    held,delta,tie,labels = cases
    tasks = schedule(seed)
    rng = random.Random(f'fusion45/style/{seed}')
    check(len(log['games'])==12 and len(log['lessons'])==9,'truncated stream')
    n = peak = 0
    memory,packets,retained = {},[],[]
    hits = np.zeros((9,5,120),int)
    old = np.zeros((9,9,120),int)
    credit = np.zeros((9,3,4),bool)
    paid,wrong = np.zeros(9,int),np.zeros(9,bool)
    qmax = np.zeros(9)
    tally = Counter()
    err = 0.
    def game(idx,review):
        nonlocal n
        g = log['games'][n]
        check(g['idx']==idx and g['review'] is review and g['style']==rng.randrange(3),'order')
        board(seed,n,g,held,cache)
        tally['moves'] += len(g['history'])
        n += 1
        return g
    for i,(j,side,key,word,scores) in enumerate(tasks):
        start = start_of(mode,(key,word,scores),memory)
        path,cards = moves(game(i,False),j,start,tally,False)
        h = len(cards)
        paid[i] = h
        peak = max(peak,(i//6+1)*1104+144+72*h)
        p = path[-1]
        t,s,_ = axes(p)
        memory[key],memory[word] = t,s
        w = signed(p)
        choices = [z for z in cards if z@w>2.e-9]
        z = min(choices,key=lambda a:round(float(a@w),10)) if choices else np.zeros(9)
        row = log['lessons'][i]
        check(row['paid']==h and 1<=h<=4,'tuition')
        for k,v in dict(start=start,post=p,weights=w,margin=z@w).items():
            err = max(err,near(row[k],v,'stored '+k))
        packets.append(np.r_[w,t[:2],s[:2],z,z@w])
        recall,diff = publish(packets)
        retained.append(recall)
        err = max(err,diff)
        if i%3==2:
            r = i//3
            moves(game(r,True),tasks[r][0],recall[r],tally,True)
        wrong[i] = scores.argmax()!=j%3
        credit[i] = [recognize(path[k],j,side) for k in (0,1,-1)]
        # Same visible start and paid stream, factor after each update.
        independent = start
        for card in cards:
            independent = product(posterior(independent,[card]))
        matrix = np.vstack((signed(path),signed(product(path[1])),signed(independent)))
        actions = picks(matrix@delta.T,tie)
        counts = (actions==labels[side][j]).reshape(len(matrix),120,360).sum(2)
        hits[i,:h+1] = counts[:h+1]
        hits[i,h+1:] = counts[h]
        joint = start[:9]+start[9:]
        qmax[i] = joint.max()
        one_possible = qmax[i]*.97>=.80-1.e-12
        one_best = float(np.max(joint*(.5+.47*np.abs(np.tanh(6*cards[0])))))
        check((round(one_best,12)>=.8)==(h==1),'single answer iff')
        if h==1:
            check(credit[i,0,:2].tolist()==credit[i,2,:2].tolist(),'one-answer relabeling')
        check(h>1 or one_possible,'impossible single answer')
        tally['possible_one'] += int(one_possible)
        tally['actual_one'] += int(h==1)
        tally['first_dependent'] += int(abs(path[1]-product(path[1])).max()>1.e-10)
        tally['first_flips'] += int((actions[1]!=actions[-2]).sum())
        tally['factor_flips'] += int((actions[h]!=actions[-1]).sum())
        tally['factor_correct'] += int(counts[-1].sum())
        tally['factor_pass'] += int(counts[-1].sum()>=PASS)
        tally['factor_better'] += int(counts[h].sum()<counts[-1].sum())
        tally['factor_worse'] += int(counts[h].sum()>counts[-1].sum())
        tally['factor_won_pass'] += int(counts[h].sum()<PASS<=counts[-1].sum())
        tally['factor_lost_pass'] += int(counts[-1].sum()<PASS<=counts[h].sum())
        tally['anchors'] += int(len(choices)>0)
        tally['forced_scope_error'] += int(axes(start)[1][j%3]*bound(4)+1.e-10<axes(start)[1].max())
        tally['initially_wrong' if wrong[i] else 'initially_right'] += 1
        tally['repaired' if wrong[i] else 'retained_scope'] += int(credit[i,2,1])
        tally['decline_after_first'] += int(counts[h].sum()<counts[1].sum())
        tally['lost_pass'] += int(counts[h].sum()<PASS<=counts[:h].sum(1).max())
    for i,(j,side,*_) in enumerate(tasks):
        weights = np.stack([v[i] for v in retained[i:]])
        after = picks(weights@delta.T,tie)
        check(np.all(after==picks(delta@packets[i][:9],tie)),'old decision changed')
        old[i:,i] = (after==labels[side][j]).reshape(9-i,120,360).sum(2)
        check(np.all(old[i:,i]==hits[i,-1]),'old pass changed')
    check(log['peak']==peak and log['end']==2208 and log['checks']==27
          and 0<=log['worst']<1.e-10,'storage ledger')
    return dict(hits=hits,old=old,paid=paid,credit=credit,wrong=wrong,qmax=qmax),tally,err


def one_answer(item: dict, select: np.ndarray) -> dict:
    """A one-reply stop can identify a sign, not change either meaning."""
    q = item['qmax']
    success = item['hits'][:,:,-1].sum(2)>=PASS
    which = select & (item['paid']==1)
    t,s,z,j = item['credit'][:,:,2,:][which].T
    passed = success[which]
    return dict(courses=int(select.sum()),possible=int((q[select]*.97>=.8-1.e-12).sum()),
                actual=int(which.sum()),min_prior=float(q[which].min()) if which.any() else None,
                time=int(t.sum()),scope=int(s.sum()),meaning=int((t&s).sum()),
                sign=int(z.sum()),joint=int(j.sum()),passed=int(passed.sum()),
                correct_joint_but_failed=int((j & ~passed).sum()),
                wrong_joint_but_passed=int((~j & passed).sum()))


def samples(item: dict, users: np.ndarray, starts: np.ndarray) -> dict:
    """Resample whole students and openings, rethreshold, and then aggregate each period."""
    h = item['hits']
    draws = starts@h.reshape(-1,120).T
    a = draws.astype(np.int64).reshape(len(users),18,9,5)
    ok = a>=PASS
    first = np.where(ok,np.arange(5),5).min(-1)
    last = 5-np.cumprod(ok[...,::-1],axis=-1).sum(-1)
    vals = dict(cost=item['paid'],n80=first,stable=last,end=a[...,4],held=ok[...,4],
                first=a[...,1],second=a[...,2])
    out = {}
    for name,sl in (('all',slice(None)),('first',slice(3)),('middle',slice(3,6)),
                    ('late',slice(6,9))):
        out[name] = {k:(users[:,:,None]*v)[...,sl].sum((1,2)) for k,v in vals.items()}
    return out


def interval(x: np.ndarray, d: int) -> list:
    return [float(x[0]/d),*np.percentile(x[1:]/d,[2.5,97.5]).tolist()]


def gate(draws: dict, report: dict) -> dict:
    """Check all five comparisons against the four original rules plus the retention test."""
    results = {}
    for k,(a,b) in CONTRASTS.items():
        entry = {}
        for group,u in draws[a].items():
            n = 162 if group=='all' else 54
            v = draws[b][group]
            estimates = {j:interval(u[j]-v[j],n*(N if j in ('end','first','second') else 1))
                         for j in u}
            estimates['per_user'] = interval(u['cost']-v['cost'],18)
            for key,triple in estimates.items():
                near(triple,report['difference'][k][group][key],k+' '+group+' '+key)
            entry[group] = estimates
        late = entry['late']
        flags = dict(bill=entry['all']['per_user'][2]<0,speed=late['stable'][2]<0,
                     score=late['end'][1]>-.01,held=late['held'][1]>=-.05,invariant=True)
        check(flags==report['benefit'][k],'different acceptance')
        results[k] = dict(checks=flags,passed=all(flags.values()),per_user=entry['all']['per_user'],
                          stable=late['stable'],end=late['end'],held=late['held'])
    return results


def run(wait: int=0) -> dict:
    """Validate all 72 immutable transcripts and compare the separately produced scorer."""
    end = time.monotonic()+wait
    def await_file(path):
        while not path.exists() and time.monotonic()<end:
            time.sleep(3.)
        return json.loads(path.read_bytes())
    keys = await_file(LOGS/'45201_both.json')['inputs']
    cases = panel(keys)
    results = {m:[] for m in MODES}
    counts = {m:Counter() for m in MODES}
    errors = dict.fromkeys(MODES,0.)
    signatures = {}
    for seed in SEEDS:
        cache = {}
        for m in MODES:
            path = LOGS/f'{seed}_{m}.json'
            log = await_file(path)
            signatures[path.name] = digest(path)
            check(log['seed']==seed and log['mode']==m and log['inputs']==keys,'source identity')
            item,tally,err = student(seed,m,log['record'],cases,cache)
            results[m].append(item)
            counts[m].update(tally)
            errors[m] = max(errors[m],err)
        print('Replayed',seed,flush=True)
    f = DATA/'soundings45_fusion.json'
    report = await_file(f)
    archive = f.with_suffix('.npz')
    check(report['arrays']==digest(archive),'array fingerprint')
    check(report['draws']==2500 and report['seed']==380013,'bootstrap plan')
    check(all(v==digest(Path(k)) for k,v in report['sources'].items()),'source fingerprint')
    check(signatures.items()<={Path(k).name:v for k,v in report['sources'].items()}.items(),
          'incomplete logs')
    rng = np.random.default_rng(380013)
    def draw(n):
        return np.vstack([np.ones(n,np.int64),rng.multinomial(n,np.full(n,1./n),2500)])
    users,starts = draw(18),draw(120).astype(float)
    draws = {}
    statistics = {}
    with np.load(archive,allow_pickle=False) as z:
        for m,rows in results.items():
            item = {k:np.stack([v[k] for v in rows]) for k in rows[0]}
            for k,v in item.items():
                if k!='qmax':
                    np.testing.assert_array_equal(z[f'{m}_{k}'],v)
            tally = counts[m]
            check(tally['paid']==item['paid'].sum() and tally['review']==432,'bill')
            for k in ('calls','moves'):
                check(tally[k]==report['ledger'][m][k],k)
            check(tally['review_correct']==report['ledger'][m]['review'][0] and
                  tally['paid_correct']==report['ledger'][m]['paid'][0],'live hits')
            hits = item['hits'][:,:,-1].sum(2)
            mask = np.ones_like(item['wrong'])
            lowest = mask & (np.array(SEEDS)[:,None]%2==0)
            strata = dict(all=mask,lowest=lowest,second=~lowest,wrong=item['wrong'],
                          late=mask & (np.arange(9)>=6))
            statistics[m] = dict(tally=dict(tally),peak_error=errors[m],
                                 passed=int((hits>=PASS).sum()),correct=int(hits.sum()),
                                 one={k:one_answer(item,v) for k,v in strata.items()})
            draws[m] = samples(item,users,starts)
    return dict(input_sha256=digest(f),npz_sha256=digest(archive),games=864,
                recall_decisions=18*4*45*N,postseal_decision_changes=0,
                joint_prior_threshold=.80/.97,meaning_odds_bound=[bound(h) for h in range(1,5)],
                paired=gate(draws,report),diagnostics=statistics)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--wait',type=int,default=0)
    result = run(cli.parse_args().wait)
    if OUT.exists():
        check(result==json.loads(OUT.read_bytes()),'audit changed')
    else:
        with OUT.open('x') as out:
            json.dump(result,out,indent=2,allow_nan=False)
            out.write('\n')
    print(result['paired'])
