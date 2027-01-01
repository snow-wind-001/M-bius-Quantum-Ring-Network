"""E44. Independent sequential replay with plain tables and integer opening totals."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np

from analysis import tide43_short_audit as old
from analysis.strait41_audit import GoBoard, L, R, TIMES, canonical, check, decisions, menu, replay

base = old.base
ROOT = base.DATA
DIR = ROOT/'quay44_games'
OUT = ROOT/'quay44_audit.json'
PANEL = ROOT/'quay44_online.json'
SPACE = ROOT/'quay44_exam.json'
MAPS = ROOT/'quay44_score.npz'
SEEDS = tuple(range(44101,44119))
LIMIT = 34560


def prepare() -> tuple:
    """Both panels are excluded from play. Retain score counts per opening for the online exam."""
    identity = json.loads(MAPS.with_suffix('.json').read_bytes())['sources']
    for path in (base.FIT,PANEL,SPACE,MAPS):
        check(base.digest(path)==identity[path.name],'mismatched '+path.name)
    data = json.loads(PANEL.read_bytes())
    rows = data['panels']
    starts, boards, _ = replay(rows,range(9240,9360))
    first, states, _ = replay(json.loads(SPACE.read_bytes())['panels'],range(9000,9120))
    check(not (starts | boards) & (first | states),'overlap between exams')
    pts = np.array([r['points'] for r in rows])
    labels = np.array([r['ownership'] for r in rows])
    truths = {}
    for sign in (1,-1):
        truth, _, tied = decisions(sign*labels,pts,True)
        truths[sign] = truth.reshape(9,-1)
    check(np.array_equal(tied.reshape(9,-1),truths[1]==truths[-1]),'tie or sign reversal')
    tie = (pts[:,R] < pts[:,L]).ravel()
    with np.load(MAPS,allow_pickle=False) as archive:
        fields = archive['online_more_scores']
        answers = decisions(fields,pts,False)[0]
        counts = (answers.reshape(9,-1)==truths[1]).reshape(9,120,360).sum(2)
        np.testing.assert_array_equal(counts,archive['online_more_correct'])
    slopes = {}
    for axis in (0,1):
        for cue in range(3):
            x = base.estimates(fields,pts,axis,cue)
            slopes[axis,cue] = (x[:,R]-x[:,L]).reshape(-1,3)
    return (truths,tie,slopes),starts|boards|first|states,data['inputs'],int(tied.sum())


def information(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Expected posterior KL for [menus,2,3] reply probabilities under a [2,3] posterior."""
    avg = (p*q).sum((1,2))[:,None,None]
    bits = q*np.log(q/avg)+(1.-q)*np.log((1.-q)/(1.-avg))
    return np.maximum(0.,(p*bits).sum((1,2)))


def alternatives(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Meaning winner [responses,menu] after either possible answer, -1 on ties."""
    probs = np.stack((1.-q,q))*p
    marginal = probs.sum(2)
    updated = .997*marginal/marginal.sum(2,keepdims=True)+.001
    unique = (np.abs(updated-updated.max(2,keepdims=True))<=1.e-10).sum(2)==1
    return np.where(unique,updated.argmax(2),-1)


def second(clerk: old.Short, logged: dict, index: int) -> dict:
    """Diagnose only after a purchase. Unobserved responses are never assigned teacher labels."""
    task,_,axis,_,_ = clerk.tasks[index]
    truth = divmod(task,3)[axis]
    first = old.winner(clerk.trace[1].sum(0))
    actual = old.winner(clerk.trace[2].sum(0))
    x = np.array(logged['x'])
    selected = int(np.flatnonzero((L==logged['ij'][0]) & (R==logged['ij'][1]))[0])
    a = .5+.47*np.tanh(6.*(x[R]-x[L]))
    q = np.stack((a,1.-a),axis=1)
    who = alternatives(clerk.trace[1],q)
    check(actual==who[logged['bit'],selected],'second posterior mismatch')
    possible = (who==truth).any(0)
    p = clerk.trace[1]
    gains = information(p,q)
    best = int(np.argmax(gains.round(10)))
    adapt = int(np.argmax((expected(p,q)+.10*gains).round(10)))
    def bound(k):
        if k==selected:
            return [int(actual==truth)]*2
        return [int(np.all(who[:,k]==truth)),int(np.any(who[:,k]==truth))]
    a,b = bound(adapt),bound(best)
    limits = [a[0]-b[1],a[1]-b[0]] if adapt!=best else [0,0]
    return dict(selected=selected,original=best,target=adapt,changed=selected!=best,post=p.tolist(),
                limits=limits,target_answers=who[:,adapt].tolist(),joint_answers=who[:,best].tolist(),
                answers=who[:,selected].tolist(), bit=logged['bit'],
                wrong_first=first>=0 and first!=truth, right_second=actual==truth,
                feasible=int(possible.sum()), available=bool(possible[selected]),
                original_available=bool(possible[best]))


ARMS = ('target','joint','random','solo','target_shift','joint_shift','random_shift')


def expected(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Expected Bayes gain before smoothing, from the two joint masses of meaning and response."""
    both = np.stack((q,1.-q))*p
    correct = both.sum(2).max(2).sum(0)
    useful = correct-p.sum(0).max()
    check(useful.min()>=-1.e-12 and correct.max()<=1.+1.e-12,'meaning information')
    return np.maximum(0.,useful)


class Table(old.Short):
    """Keep all past readouts fixed. Check a counterfactual half share at each update."""

    def recall(self, index: int) -> tuple:
        return base.prior.mixed(self.archives[index],self.names[self.tasks[index][1]],True)

    def verify(self) -> None:
        self.peak = max(self.peak, self.memory()+8*(6+3*len(self.cards)))
        for j, (_, normal, margin) in enumerate(self.archives):
            if margin <= 0:
                continue
            active, half, fixed, _ = self.recall(j)
            ratio = float(normal@active)/margin
            check(abs(ratio-1.)<=1.e-10 and np.array_equal(active,fixed),'changed old margin')
            self.lowest = min(ratio,self.lowest)
            self.counts['checks'] += 1
            self.counts['wrong_half'] += int(normal@half < -1.e-10)
            self.counts['unsafe_half'] += int(normal@half < .75*margin-1.e-10)


def decide(seed: int, x: np.ndarray, points: list, clerk: Table, review: bool, idx: int) -> tuple:
    """Recompute all scores from pre-feedback probabilities. Access no receipt or target."""
    if review:
        pair, score, buy = 0, 0., False
        weights = clerk.recall(idx)[0]
    else:
        p = clerk.trace[-1]
        weights = p[0]-p[1]
        right = .5+.47*np.tanh(6.*(x[R]-x[L]))
        q = np.stack((right,1.-right),axis=1)
        scores = information(p,q)
        n = len(clerk.cards)
        kind = clerk.mode.split('_')[0]
        if n==1 and kind in ('target','solo'):
            scores = expected(p,q)+.1*scores
        if n==1 and kind=='random':
            best = random.Random(f'quay44/{seed}/{idx}').randrange(len(scores))
        else:
            best = int(np.argmax(np.round(scores,10)))
        score = float(scores[best])
        buy = n<2 or (n<4 and round(float(p.max()),12)<.80)
        pair = best if buy else 0
    a,b = int(L[pair]),int(R[pair])
    gap = float(weights@(x[b]-x[a]))
    act = int(gap>1.e-12 or (abs(gap)<=1.e-12 and points[b]<points[a]))
    return a,b,act,score,buy


def game(seed: int, clerk: Table, logged: dict, index: int, style: int, review: bool, offset: int,
         exam: set, checked: set) -> None:
    """Use the stored menus. Check seeded candidates and entire legal games, without CNN calls."""
    history = logged['history']
    number = clerk.counts['games']
    check(logged['style']==style and logged['review'] is review and logged['idx']==index
          and len(logged['events'])==8 and history[-2:]==[100,100] and 48<len(history)<425,
          'wrong game')
    opening = random.Random(330000000+100*(20000000+seed)+number)
    current = random.Random(420010000+seed*100+number)
    fingerprint = number,style,tuple(history)
    board, visits = GoBoard(10), [0]*100
    for depth,action in enumerate(history):
        if depth%4==0 and 8<=depth<=48:
            check(canonical(board) not in exam, 'exam board overlap')
        if depth not in TIMES:
            if fingerprint not in checked:
                expected = menu(board,opening,1)[0] if depth<8 else base.prior.fill(board,style,current,visits)
                check(expected==action, 'continuation')
            board.play(action)
            continue
        k = TIMES.index(depth)
        event = logged['events'][k]
        points = menu(board,random.Random(421100000+seed*1000+number*10+k),16)
        x = np.asarray(event['x'],dtype=float)
        check(x.shape==(16,3) and np.isfinite(x).all() and abs(x).max()<=2.+1.e-12, 'menu range')
        a,b,act,score,buy = decide(seed,x,points,clerk,review,index)
        check(event['points']==points and event['ij']==[a,b] and event['buy'] is buy
              and abs(score-event['gain'])<1.e-9 and act==event['act']
              and points[(a,b)[act]]==action, 'prequential decision')
        if buy:
            check(offset+k==len(clerk.cards), 'payment after a stop')
        board.play(action)
        clerk.counts['actions'] += 1
        receipt = buy or review
        calls = (1+int(clerk.tasks[index][0]>=3))*int(receipt)
        ns = event['ns']
        check(0<event['field_ns']<=ns[0] and (ns[1]>0)==receipt and (ns[2]>0)==buy,'billing times')
        check(event['calls']==calls and (event['change'] is not None)==buy, 'receipt')
        if not receipt:
            check(event['bit'] is None, 'unpaid answer')
            continue
        bit = event['bit']
        check(type(bit) is int and bit in (0,1), 'invalid response')
        name = 'review' if review else 'teaching'
        clerk.counts[name] += 1
        clerk.counts[name+'_correct'] += int(act==bit)
        clerk.counts[name+'_calls'] += calls
        if buy:
            if not clerk.cards:
                clerk.counts['first_paid'] += 1
                clerk.counts['first_correct'] += int(act==bit)
            clerk.update((2*bit-1)*(x[b]-x[a]),event['change'])
    checked.add(fingerprint)
    check(board.game_over, 'not terminal')
    clerk.counts['games'] += 1
    clerk.counts['moves'] += len(history)


def ledger(seed: int, mode: str, record: dict, exam: set, checked: set, shift_solo: bool=False) -> Table:
    clerk = Table(mode,old.tasks(seed,mode.endswith('_shift') or shift_solo))
    rng = random.Random(f'stream42/{seed}')
    check(len(record['lessons'])==9 and len(record['games'])==21, 'course count')
    clerk.second = []
    for i in range(9):
        clerk.begin(i)
        opening = record['games'][clerk.counts['games']]
        for offset,style in enumerate(rng.sample(range(3),2)):
            game(seed, clerk, record['games'][clerk.counts['games']], i,style,False,offset*8,exam,checked)
        clerk.second.append(second(clerk,opening['events'][1],i))
        clerk.seal(record['lessons'][i])
        if i%3==2:
            game(seed,clerk,record['games'][clerk.counts['games']],i//3,rng.randrange(3),True,0,exam,checked)
    if shift_solo:
        check(mode=='solo', 'incorrect renaming')
        # A hypothetical mixture may change under renaming, though actual frozen recall cannot.
        record = dict(record,guard=dict(record['guard'],reversed=clerk.counts['wrong_half']))
    clerk.inspect(record)
    return clerk


def resample(data: dict) -> dict:
    """Recompute the crossed bootstrap, retaining all 9 lessons of each learner."""
    rng = np.random.default_rng(380013)
    def draws(n):
        return np.vstack((np.ones(n,dtype=np.int64),rng.multinomial(n,np.full(n,1./n),2500)))
    people, openings = draws(len(SEEDS)), draws(120).astype(float)
    out = {}
    for arm,d in data.items():
        # Exact equality per opening is stronger than zero overall forgetting.
        for j in range(9):
            check(np.all(d['old'][:,j:,j]==d['hits'][:,j,-1,None,:]),'old count changed')
        check(np.all(d['hits'][:,:,4:]==d['hits'][:,:,4:5]),'unexpected late answer')
        x = d['hits'][:,:,:5].astype(float)
        parts = []
        for k in range(0,len(people),64):
            w = people[k:k+64]
            z = (x@openings[k:k+64].T).transpose(3,0,1,2)
            check(np.array_equal(z,np.rint(z)),'fractional opening totals')
            z = z.astype(np.int64)
            over = z>=LIMIT
            check(not over[...,0].any(),'unexpected high start')
            first = np.where(over.any(-1),over.argmax(-1),5)
            stable = 5-over[...,::-1].argmin(-1)
            def reduce(v):
                return (v*w[:,:,None]).sum(1)
            parts.append(dict(n80=reduce(np.where(first==5,17,first)),
                              stable=reduce(np.where(stable==5,17,stable)),
                              first5=reduce(first),stable5=reduce(stable),
                              held=reduce(over[...,4]),end=reduce(z[...,4]),
                              second=reduce(z[...,2]), second_pass=reduce(over[...,2]),
                              meaning_second=w@d['meaning_second'],
                              meaning_first=w@d['meaning_first'],meaning_final=w@d['meaning_final'],
                              cost=w@d['paid'],gain=reduce(z[...,4]-z[...,0])))
        out[arm] = {name:np.concatenate([p[name] for p in parts]) for name in parts[0]}

    def interval(totals,unit=1):
        check(totals.dtype.kind=='i' and len(totals)==2501,'integer resampling')
        values = totals.sum(1)
        ci = np.percentile(values[1:],(2.5,97.5))
        return (np.r_[values[0],ci]/(len(SEEDS)*totals.shape[1]*unit)).tolist()

    def contrast(x,y):
        delta = {key:x[key]-y[key] for key in x}
        parts = {}
        for stage,span in [('early',slice(0,3)),('middle',slice(3,6)),
                           ('late',slice(6,None)),('all',slice(None))]:
            parts[stage] = {k:interval(v[:,span],43200 if k in ('end','second','gain') else 1)
                            for k,v in delta.items()}
            parts[stage]['worst'] = [0.,0.,0.]
        parts['total'] = interval(delta['cost'].sum(1,keepdims=True))
        parts['trend'] = interval(delta['cost'][:,6:]-delta['cost'][:,:3])
        return parts
    return {env:{name:contrast(out[arms['bank']],out[key]) for name,key in arms.items()
                 if name!='bank'} for env,arms in groups().items()}


def groups() -> dict:
    """Map output prefixes to the independently executed conditions."""
    return {env:dict(bank='target'+s,joint='joint'+s,random='random'+s,solo='solo')
            for env,s in [('stable',''),('shift','_shift')]}


def summarize(members: list, mode: str) -> dict:
    """Separate errors, unresolved ties, and losses of an originally correct meaning."""
    record = old.aggregate(members,mode)
    rows = [r for s in members for r in s['arms'][mode]['rows']]
    wrong = [r['probe'] for r in rows if r['probe']['wrong_first']]
    summary = dict(wrong=len(wrong), corrected=sum(r['right_second'] for r in wrong),
                   menu_impossible=sum(r['feasible']==0 for r in wrong),
                   chosen_impossible=sum(r['feasible']>0 and not r['available'] for r in wrong),
                   flipped_only=sum(r['available'] and not r['right_second'] for r in wrong),
                   enable_vs_joint=sum(r['available'] and not r['original_available'] for r in wrong),
                   disable_vs_joint=sum(not r['available'] and r['original_available'] for r in wrong),
                   changed=sum(row['probe']['changed'] for row in rows))
    check(summary['wrong']==sum(summary[k] for k in
          ('corrected','menu_impossible','chosen_impossible','flipped_only')),'incomplete cases')
    if mode.startswith('joint'):
        check(summary['changed']==0,'joint pair')
    record['second'] = summary
    return record


def bounds(members: list, mode: str) -> dict:
    """Without buying counterfactual labels, sum outer bounds on single-step target minus joint."""
    result = {}
    seq = [s['arms'][mode]['rows'] for s in members]
    for stage,span in [('early',slice(0,3)),('middle',slice(3,6)),
                       ('late',slice(6,None)),('all',slice(None))]:
        probes = [r['probe'] for rows in seq for r in rows[span]]
        limits = np.array([p['limits'] for p in probes])
        result[stage] = dict(size=len(probes),same=sum(p['target']==p['original'] for p in probes),
            point=int((limits[:,0]==limits[:,1]).sum()),lower=int(limits[:,0].sum()),
            upper=int(limits[:,1].sum()),gain=int((limits[:,0]==1).sum()),loss=int((limits[:,1]==-1).sum()))
    return result


def inputs(keys: dict, panel: dict) -> None:
    files = ('analysis/quay44_plan.md','mqr/studies/tide43_adjoint.py',
             'mqr/studies/tide43_mixture.py','mqr/studies/tide43_short.py',
             'mqr/studies/quay44_student.py','experiments/quay44_run.py','experiments/tide43_switch.py')
    check(set(files)<=keys.keys(),'missing dependencies')
    base.validate_sources(keys,panel)


def audit(wait: int) -> dict:
    """Only consume E44 exam estimates and the primary play records, no teacher or fork labels."""
    deadline = time.monotonic()+wait
    def wait_for(path):
        while not path.is_file():
            if time.monotonic()>=deadline:
                raise FileNotFoundError(path)
            time.sleep(3)

    wait_for(MAPS.with_suffix('.json'))
    cases, exam, panel, ties = prepare()
    sources = [Path(__file__),Path(old.__file__),Path(base.__file__),Path(base.prior.__file__),
               PANEL,SPACE,MAPS,MAPS.with_suffix('.json')]
    locked = {p.name:base.digest(p) for p in sources}
    logs, members, all_arrays = {}, [], []
    keys = None
    for seed in SEEDS:
        checked, arms, arrays, early = set(),{},{},{}
        for mode in ARMS:
            source = DIR/f'{seed}_{mode}.json'
            wait_for(source)
            entry = json.loads(source.read_bytes())
            logs[source.name] = base.digest(source)
            check(entry['seed']==seed and entry['mode']==mode,'unexpected log')
            if keys is None:
                keys = entry['inputs']
                inputs(keys,panel)
            check(entry['inputs']==keys,'mismatched learner sources')
            record = entry['record']
            clerk = ledger(seed,mode,record,exam,checked)
            arms[mode],arrays[mode] = old.diagnose(clerk,cases)
            rows = arms[mode]['rows']
            for row,probe in zip(rows,clerk.second,strict=True):
                row['probe'] = probe
                check(min(row['old'])==max(row['old'])==row['correct'],'frozen score')
            for step,j in [('first',1),('second',2),('final',-1)]:
                arrays[mode]['meaning_'+step] = np.array([int(row['prefix'][j]['meaning']==row['target'])
                                                           for row in rows])
            kind = 'target' if mode=='solo' else mode.split('_')[0]
            initial = record['games'][:7]
            if kind in early:
                for a,b in zip(initial,early[kind],strict=True):
                    check(a['history']==b['history'],'first stage mismatch')
                    for x,y in zip(a['events'],b['events'],strict=True):
                        check(all(x[k]==y[k] for k in ('points','x','ij','act','buy','bit')),'first stage')
                np.testing.assert_array_equal(arrays[kind]['hits'][:3],arrays[mode]['hits'][:3])
            else:
                early[kind] = initial
            if mode=='solo':
                alternate = ledger(seed,mode,record,exam,checked,True)
                _,rerun = old.diagnose(alternate,cases)
                for channel in ('paid','hits','old'):
                    np.testing.assert_array_equal(arrays[mode][channel],rerun[channel])
        members.append(dict(seed=seed,arms=arms,distinct=len(checked)))
        all_arrays.append(arrays)
        print(seed,[(k,arms[k]['events']['teaching'],sum(r['passed'] for r in arms[k]['rows']))
                   for k in ARMS],flush=True)
    data = {m:{k:np.stack([entry[m][k] for entry in all_arrays]) for k in all_arrays[0][m]}
            for m in ARMS}
    index = {f'{env}_{name}_{k}':base.array_digest(data[m][k]) for env,arms in groups().items()
             for name,m in arms.items() for k in ('paid','hits','old')}
    paired = resample(data)
    inputs(keys,panel)
    for filename,expected in logs.items():
        check(base.digest(DIR/filename)==expected,'changed log')
    check(locked=={p.name:base.digest(p) for p in sources},'read dependency changed')
    return dict(arms={m:summarize(members,m) for m in ARMS},
                bounds={m:bounds(members,m) for m in ARMS},
                paired=paired,arrays=index,logs=logs,students=members,ties=ties,sources=locked)


def compare(path: Path) -> None:
    """Validate main count arrays and paired resamples against this independent reconstruction."""
    independent = json.loads(OUT.read_bytes())
    primary = json.loads(path.with_suffix('.json').read_bytes())
    check(primary['arrays']==base.digest(path),'main scores')
    for name,digest in independent['logs'].items():
        check(primary['sources'][str(DIR/name)]==digest,'log checksum')
    total = 0
    with np.load(path,allow_pickle=False) as arrays:
        for name,sig in independent['arrays'].items():
            a = arrays[name]
            check(a.dtype.kind in 'iu' and a.min()>=0 and a.max()<=360,'count range')
            check(base.array_digest(a)==sig,name)
            total += a.size
    print('matched',len(independent['arrays']),'integer arrays',total)
    for env,arms in groups().items():
        for name,mode in arms.items():
            a = independent['arms'][mode]
            e = a['events']
            b = primary[env]['ledger'][name]
            check(b['paid']==[e['teaching_correct'],e['teaching']]
                  and b['review']==[e['review_correct'],e['review']]
                  and b['calls']==e['teaching_calls']+e['review_calls']
                  and b['nonzero']==e['nonzero'] and b['peak']==a['peak'] and b['last']==a['end']
                  and b['guard']['checks']==e['checks'] and b['guard']['clips']==e['clips']==0,
                  'primary ledger')
            if name=='bank':
                continue
            local = independent['paired'][env][name]
            for stage in ('early','middle','late','all'):
                for k in ('end','held','n80','stable','gain','worst','cost'):
                    np.testing.assert_allclose(local[stage][k],primary[env]['difference'][name][stage][k],
                                               rtol=0.,atol=1.e-12)
            np.testing.assert_allclose(local['total'],primary[env]['cumulative'][name][-1],
                                       rtol=0.,atol=1.e-12)
        print(env,'matched')


def fork_result() -> dict:
    """Open the additional receipts only after independent bounds are finalized."""
    evidence = json.loads(OUT.read_bytes())
    cases,_,_,_ = prepare()
    labels,tie,slopes = cases
    control = ROOT/'quay44_forks'
    files,details = {},{}
    for mode in ('target','joint','target_shift','joint_shift'):
        key = 'joint' if mode.startswith('target') else 'target'
        learners = []
        for member in evidence['students']:
            name = f"{member['seed']}_{mode}.json"
            path = control/name
            doc = json.loads(path.read_bytes())
            files[name] = base.digest(path)
            source = DIR/name
            check(doc['sources'][name]==evidence['logs'][name]==base.digest(source),'changed trajectory')
            for ref in ('experiments/quay44_fork.py','analysis/quay44_fork_plan.md'):
                check(doc['sources'][Path(ref).name]==base.digest(ROOT.parents[1]/ref),'fork code')
            games = [g for g in json.loads(source.read_bytes())['record']['games'] if not g['review']]
            student = []
            for i,(r,alt) in enumerate(zip(member['arms'][mode]['rows'],doc['rows'],strict=True)):
                probe = r['probe']
                p = np.array(probe['post'])
                b = probe['original' if key=='joint' else 'target']
                second_event = games[2*i]['events'][1]
                x,points = np.array(second_event['x']),second_event['points']
                pair = [int(L[b]),int(R[b])]
                gap = x[pair[1]]-x[pair[0]]
                value = float((p[0]-p[1])@gap)
                act = int(value>1.e-12 or (abs(value)<=1.e-12 and points[pair[1]]<points[pair[0]]))
                same = b==probe['selected']
                check(alt['ij']==pair and alt['act']==act and alt['same'] is same,'alternate action')
                check(alt['calls']==(1+int(r['task']>=3))*int(not same),'fork fee')
                if same:
                    check(alt['bit']==probe['bit'],'changed answer to same question')
                board = GoBoard(10)
                for a in games[2*i]['history'][:TIMES[1]]:
                    board.play(a)
                board.play(points[pair[act]])
                bit = alt['bit']
                check(type(bit) is int and bit in (0,1),'missing receipt')
                post = base.prior.posterior(p,(2*bit-1)*gap)
                winner = old.winner(post.sum(0))
                check(winner==probe[key+'_answers'][bit],'possible reply winners')
                direction = 1 if key=='target' else -1
                delta = direction*(int(winner==r['target'])-int(probe['right_second']))
                lo,hi = probe['limits']
                check(lo<=delta<=hi,'alternative outside pre-receipt bounds')
                task,_,axis,cue,sign = old.tasks(member['seed'],mode.endswith('_shift'))[i]
                score = (post[0]-post[1])@slopes[axis,cue].T
                hit = np.where(abs(score)<=1.e-12,tie,score>0.)==labels[sign][task]
                count = int(hit.sum())
                if same:
                    check(count==r['trace'][2],'same point score')
                student.append(dict(delta=delta,points=direction*(count-r['trace'][2]),
                                    calls=alt['calls'],same=int(same)))
            learners.append(student)
        by_stage = {}
        for stage,span in [('early',slice(0,3)),('middle',slice(3,6)),
                           ('late',slice(6,None)),('all',slice(None))]:
            rows = [r for s in learners for r in s[span]]
            summary = {k:sum(r[k] for r in rows) for k in rows[0]}
            summary['n'] = len(rows)
            summary['gain'] = sum(r['delta']==1 for r in rows)
            summary['loss'] = sum(r['delta']==-1 for r in rows)
            summary['accuracy'] = summary['points']/(43200*len(rows))
            by_stage[stage] = summary
        details[mode] = by_stage
    return dict(independent=base.digest(OUT),files=files,results=details)


def save(path: Path, result: dict) -> None:
    output = json.dumps(result,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    if path.exists():
        check(json.loads(path.read_bytes())==json.loads(output),'changed independent result')
    else:
        with path.open('x') as f:
            f.write(output)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--wait',type=int,default=0)
    selection = cli.add_mutually_exclusive_group()
    selection.add_argument('--compare',type=Path)
    selection.add_argument('--fork',action='store_true')
    args = cli.parse_args()
    if args.compare:
        compare(args.compare)
    elif args.fork:
        result = fork_result()
        save(ROOT/'quay44_audit_fork.json',result)
        print(result['results'])
    else:
        result = audit(args.wait)
        save(OUT,result)
        print(result['bounds']['target_shift']['middle'])
