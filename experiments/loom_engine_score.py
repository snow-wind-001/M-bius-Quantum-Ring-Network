"""E32. Audit the physical bills, replay acquisition boundaries, evaluate unused boards."""
from __future__ import annotations

import json
from time import perf_counter

import numpy as np

from experiments import loom_engine as sim
from experiments.arc_engine_log_score import boards as board_keys, prior_boards
from experiments.arc_engine_score import Exam as OldExam, interval, observe, times
from experiments.dune_engine import AT, DATA, ROOT, digest, require
from experiments.reef_engine_dev import save
from mqr.studies.arc_engine import Ranker, features, rank_receipt
from mqr.studies.loom_engine import Learner, Schedule, extend

OUT = DATA/'loom_engine.json'
ARMS = (*sim.ARMS,'matched','free','legacy','hold')
RESTART = ('matched','fresh')
B = 2500


class Legacy(Ranker):
    """E31 spatial dictionary and initial metric under E32's repeated anchor protocol."""

    def protect(self, last: bool, enabled: bool = True) -> None:
        Learner.protect(self, last, enabled)


def historical() -> set:
    keys = prior_boards()
    raw = json.loads((DATA/'arc_engine_log_games.json').read_text())
    for pair in raw['tests'].values():
        for r in pair:
            keys.update(board_keys(r['history'],(len(r['history']),)))
    for s in raw['streams'].values():
        for path in s['games'].values():
            for g in path:
                keys.update(board_keys(g['history'],AT))
    return keys


def prepare(stream: dict, positions: set) -> dict:
    """Reconstruct the actual public inputs once, independently of all stored probabilities."""
    result = {}
    for arm, path in stream['paths'].items():
        result[arm] = []
        for j,game in enumerate(path, 7 if arm=='fresh' else 0):
            require(game['j']==j and game['domain']==stream['order'][0 if j==21 else j//7],
                    'course order')
            require(game['review']==(j==21 or j%7==6) and game['history'][-2:]==[100,100],
                    'terminal or audit flag')
            require(game['quota']==sum(e['buy'] for e in game['events']), 'wrong quota')
            if game['review']:
                require(not game['quota'], 'teaching during audit')
            if arm=='random':
                require(game['quota']==stream['paths']['active'][j]['quota'],'unequal budget')
            views = []
            for t,event in zip(AT,game['events'],strict=True):
                require((event['p'] is not None)==(game['review'] or event['buy']),
                        'unpaid oracle or missing receipt')
                require(game['history'][t]==event['choices'][event['pick']], 'decision')
                x,board = observe(game['history'][:t],event['choices'])
                positions.add(board)
                views.append(x)
            result[arm].append((game,views))
    result['fresh'] = result['full'][:7]+result['fresh']
    return result


def replay(seed: int, arm: str, paths: dict) -> dict:
    """Every training operation reads only the public menu and actually purchased ranks."""
    model = Legacy() if arm=='legacy' else Learner()
    schedule = Schedule()
    weights, charges, lengths, updates, audits, old_drift, anchors = [],[],[],[],[],[],[]
    real = arm in sim.ARMS
    restart = arm in RESTART
    peak = model.size()
    path = paths[arm if real else 'active']
    for j,(game,xs) in enumerate(path):
        stage = min(j//7,2)
        if j % 7==0 and j < 21:
            if j:
                if restart:
                    model = Learner()
                    model.changed = True
                else:
                    model.protect(last=j==14,enabled=arm!='free')
            weights.append([model.w.copy()])
            charges.append([])
            lengths.append([])
            updates.append([])
        if game['review']:
            audits.append([])
        if arm=='active' and not game['review']:
            require(game['quota']==schedule.k, 'incorrect causal quota')
        if j==21 and restart:
            model.w = weights[0][-1].copy()
        selected = sim.pick_times(game['quota'],seed,j)
        used, recent = 0,[]
        for k,(event,base) in enumerate(zip(game['events'],xs,strict=True)):
            x = features(base) if arm=='legacy' else extend(base)
            pick,margin = model.propose(x,event['choices'])
            if real:
                require((pick,margin)==(event['pick'],event['margin']), 'committed move')
            if game['review']:
                a,b = event['p'][:2]
                audits[-1].append((int(b>a)-int(a>b))*(2*pick-1))
                require(event['step']==0., 'assessment update')
                continue
            if arm=='active':
                v,merit = model.utility(x)
                recent.append([v,merit])
                buy = schedule.buy(merit,used,k)
            elif arm=='random':
                buy = k in selected
            elif arm in ('full','fresh'):
                buy = True
            else:
                buy = event['buy']
            require(buy==event['buy'],'inferred purchase')
            used += int(buy)
            before = model.updates
            step = model.learn(x,rank_receipt(event['p'])) if buy else 0.
            if real:
                require(event['step']==step,'update mismatch')
            weights[-1].append(model.w.copy())
            charges[-1].append(int(buy))
            lengths[-1].append(step)
            updates[-1].append(model.updates-before)
        if recent:
            require(recent==game['recent'],'selection score')
            schedule.finish(recent)
        peak = max(peak,model.peak+(stage*model.w.nbytes if restart else 0))
        if j in (6,13,20):
            old_drift.append(model.drift)
            anchors.append(len(model.fixed))
    require(len(audits)==4 and all(len(w)==49 for w in weights),'checkpoints')
    if arm=='hold':
        # Separate no-update counterfactual for each course. Its start is the active snapshot.
        weights = [[course[0]]*49 for course in weights]
        charges = np.zeros((3,48),int)
        lengths = np.zeros((3,48))
        updates = np.zeros((3,48),int)
    return dict(w=np.array(weights),bills=np.array(charges),lengths=np.array(lengths),
                updates=np.array(updates),audits=np.array(audits),peak=peak,
                final=model.size()+(2*model.w.nbytes if restart else 0),
                drift=old_drift,anchors=anchors)


class Exam(OldExam):
    """Each resampling unit contains all 120 related pair comparisons."""

    def __init__(self,cases: list):
        super().__init__(cases)
        self.lift = extend(self.x)
        self.n = self.strict.sum(1)
        self.n_positive = self.positive.sum(1)

    def counts(self,w: np.ndarray) -> tuple:
        from mqr.studies.arc_engine import L, R
        mat = self.x if w.shape[1]==129 else self.lift
        scores = (w @ mat.reshape(-1,w.shape[1]).T).reshape(len(w),len(mat),16)
        m = scores[:,:,R]-scores[:,:,L]
        correct = ((m>0) | ((m==0)&self.tie))==(self.y>0)
        return (correct & self.strict).sum(2),(correct[-1] & self.positive).sum(1)


def draw(orders: np.ndarray) -> tuple:
    """Preserve both students of each domain permutation and pair all test prefixes."""
    rng = np.random.default_rng(328888)
    users = np.ones((B+1,len(orders)))
    for order in sim.ORDERS:
        ix = np.flatnonzero((orders==order).all(1))
        require(len(ix)==2, 'order balance')
        users[1:,ix] = rng.multinomial(2,[.5,.5],B)
    cases = np.ones((B+1,sim.N))
    cases[1:] = rng.multinomial(sim.N,np.full(sim.N,1./sim.N),B)
    return users/len(orders), cases


def paid_times(rate: np.ndarray, bills: np.ndarray) -> tuple:
    """Convert opportunity indices to cumulative paid labels. Every failure costs 49."""
    require(rate.shape[-1]==49 and bills.shape==(48,), 'timing')
    cost = np.r_[0,np.cumsum(bills),49]
    first,stable = times(rate)
    return cost[first],cost[stable]


def assessment(rows: list, orders: np.ndarray, exams: list, users: np.ndarray,
               cases: np.ndarray, arm: str) -> tuple:
    """Recompute curves, passage times and historical worst losses in every replicate."""
    trials = []
    stats = {}
    n = [cases @ ex.n for ex in exams]
    positives = [cases @ ex.n_positive for ex in exams]
    require(min(d.min() for d in n+positives)>0,'empty assessment')

    def put(key: str, i: int, stage: int, value) -> None:
        if key not in stats:
            stats[key] = np.zeros((B+1,3))
        stats[key][:,stage] += users[:,i]*value

    for i,(row,order) in enumerate(zip(rows,orders,strict=True)):
        stage_data = []
        for t,d in enumerate(order):
            w = row['w'][t]
            hits,pos = exams[d].counts(w)
            rate = (cases @ hits.T)/n[d][:,None]
            bill = row['bills'][t]
            first,stable = paid_times(rate,bill)
            for key,value in dict(start=rate[:,0],end=rate[:,-1],gain=rate[:,-1]-rate[:,0],
                                  half=.5+(rate[:,-1]-.5)*(n[d]/(120*sim.N)),
                                  positive=(cases @ pos)/positives[d],
                                  paid=bill.sum(),n80=first,stable=stable,met=first<49,
                                  held=stable<49,free=first==0,new=(first>0)&(first<49),
                                  paid_held=(stable>0)&(stable<49)).items():
                put(key,i,t,value)
            data = dict(domain=int(d),earned=rate[0].tolist(),first=int(first[0]),
                        stable=int(stable[0]),paid=int(bill.sum()),updated=int(row['updates'][t].sum()),
                        step_sum=float(row['lengths'][t].sum()))
            if t < 2 and arm!='hold':
                if arm in RESTART:
                    old = rate[:,-1:]
                else:
                    after = row['w'][t+1:,1:].reshape(-1,w.shape[1])
                    old_hits,_ = exams[d].counts(after)
                    old = (cases @ old_hits.T)/n[d][:,None]
                worst = np.maximum(0.,rate[:,-1]-old.min(1))
                put('forget',i,t,worst)
                put('retained',i,t,old[:,-1])
                data.update(worst=float(worst[0]),retained=float(old[0,-1]))
            stage_data.append(data)
        trials.append(stage_data)
    metrics = {}
    for key,group in stats.items():
        for t in range(2 if key in ('forget','retained') else 3):
            metrics[key+str(t+1)] = group[:,t]
        metrics[key] = (group[:,:2] if key in ('forget','retained') else group[:,1:]).mean(1)
    metrics['total'] = stats['paid'].sum(1)
    metrics['first_reduction'] = stats['paid'][:,0]-stats['paid'][:,1]
    metrics['second_reduction'] = stats['paid'][:,1]-stats['paid'][:,2]
    if arm in sim.ARMS:
        p = np.stack([r['audits'] for r in rows])
        for name,ix in [('audit1',[0]),('audit2',[1]),('audit3',[2]),('return',[3]),('action',[1,2])]:
            values = p[:,ix].reshape(len(p),-1)
            strict = users @ (values!=0).sum(1)
            require(strict.min()>0,'empty review')
            metrics[name] = (users @ (values==1).sum(1))/strict
            metrics[name+'_half'] = (1.+users @ values.mean(1))/2.
    return metrics,trials


def fees(rows: list, real: bool) -> dict:
    result = []
    for t in range(3):
        bills = np.stack([r['bills'][t] for r in rows])
        paid = int(bills.sum())
        steps = sum(r['lengths'][t].sum() for r in rows)
        result.append(dict(paid=paid,bits=64*paid,updated=int(sum(r['updates'][t].sum() for r in rows)),
                           purchased_by_turn=bills.reshape(-1,8).sum(0).tolist(),
                           step_per_purchase=float(steps/max(1,paid))))
    summary = dict(ledger=result,peak=max(r['peak'] for r in rows),final=max(r['final'] for r in rows),
                   drift=max(max(r['drift']) for r in rows),anchors=sum(r['anchors'][-1] for r in rows))
    if real:
        p = np.stack([r['audits'] for r in rows])
        summary['assessments'] = [dict(right=int((x==1).sum()),strict=int((x!=0).sum()),n=x.size)
                                  for x in p.transpose(1,0,2)]
    return summary


def game_summary(streams: list) -> dict:
    result = {}
    for arm in sim.ARMS:
        path = [g for s in streams for g in s['paths'][arm]]
        paid = sum(g['quota'] for g in path)
        count = sum(e['p'] is not None for g in path for e in g['events'])
        review = 8*sum(g['review'] for g in path)
        require(count==paid+review,'cost')
        result[arm] = dict(n=len(path),wins=sum(g['score']>0 for g in path),paid=paid,
                           review=review,skipped=8*len(path)-count,
                           mean_length=float(np.mean([len(g['history']) for g in path])))
    return result


def main() -> None:
    start = perf_counter()
    raw = json.loads(sim.OUT.read_text())
    require(raw['inputs']==sim.inputs(),'changed acquisition')
    streams = [raw['streams'][str(seed)] for seed in sim.SEEDS]
    orders = np.array([r['order'] for r in streams])
    positions = set()
    rows = {a:[] for a in ARMS}
    for seed,stream in zip(sim.SEEDS,streams,strict=True):
        observed = prepare(stream,positions)
        for arm in ARMS:
            rows[arm].append(replay(seed,arm,observed))
        print('checked',seed,flush=True)
    tests = [raw['tests'][str(j)] for j in range(sim.N)]
    for j,group in enumerate(tests):
        require(all(case['history'][:8]==group[0]['history'][:8] and
                    len(case['history'])==AT[1+j%7] for case in group),'exam prefix')
    exams = [Exam([r[d] for r in tests]) for d in range(3)]
    held = set.union(*(ex.boards for ex in exams))
    prior = historical()
    require(len(held)==3*sim.N and not held & (positions|prior),'board overlap')
    games = game_summary(streams)
    result = dict(raw=digest(sim.OUT),code=digest(ROOT/'experiments/loom_engine_score.py'),
                  seeds=sim.SEEDS,orders=orders.tolist(),games=games,seconds=raw['seconds'],
                  bootstrap=B,positions=len(positions),historical=len(prior),held=len(held),
                  strict=[int(e.n.sum()) for e in exams],positive=[int(e.n_positive.sum()) for e in exams],
                  teacher_calls=sum(g['paid']+g['review'] for g in games.values())+3*sim.N,
                  estimates={},trials={},summaries={},difference={})
    users,cases = draw(orders)
    measured = {}
    for arm in ARMS:
        metrics,trials = assessment(rows[arm],orders,exams,users,cases,arm)
        measured[arm] = metrics
        result['estimates'][arm] = {k:interval(v) for k,v in metrics.items()}
        result['trials'][arm] = trials
        if arm!='hold':
            result['summaries'][arm] = fees(rows[arm],arm in sim.ARMS)
        if arm!='active':
            result['difference'][arm] = {k:interval(measured['active'][k]-v) for k,v in metrics.items()}
        print(arm,interval(metrics['end']),interval(metrics['total']),flush=True)
    a,diff = result['estimates']['active'],result['difference']
    result['gates'] = dict(decreasing=min(a['first_reduction'][1],a['second_reduction'][1])>0.,
                           within_full=diff['full']['end'][1]>-.015,
                           better_cold=diff['fresh']['end'][1]>0.,
                           better_timing=diff['random']['end'][1]>0.)
    save(OUT,result)
    print(result['gates'],'seconds',perf_counter()-start)


if __name__ == '__main__':
    main()
