"""E43C. Direct probability tables and full six-state kernels on the signed, paid events."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np

from analysis import tide43_audit as base
from analysis.strait41_audit import GoBoard, L, R, TIMES, check, menu, canonical

ROOT = base.DATA
DIR = ROOT/'tide43_short_games'
OUT = ROOT/'tide43_short_audit.json'
SEEDS = base.SEEDS
MODES = ('stable','solo','shift')
LABELS = ('青','橙','紫')
UNIFORM = np.full(3,1./3.)
SMOOTH = .997*np.eye(6)+.0005


def tasks(seed: int, shift: bool) -> list:
    """Recover all targets, names and public directions from the public generation protocol."""
    rotate = random.Random(f'tide43/{seed}').choice((-1,1))
    signs = random.Random(f'side42/{seed}')
    lessons = []
    for i,(target,label,axis,cue) in enumerate(base.curriculum(seed)):
        if shift and 3<=i<6:
            label = LABELS[(LABELS.index(label)+rotate)%3]
        lessons.append((target,label,axis,cue,signs.choice((1,-1))))
    for label in LABELS:
        indices = [divmod(t,3)[axis] for t,k,axis,_,_ in lessons if label==k]
        check(len(indices)==3 and indices[0]==indices[-1] and
              (indices[0]!=indices[1])==shift, 'incorrect naming intervention')
    return lessons


def winner(values: np.ndarray) -> int:
    """No forced tie break when diagnosing a categorical decision."""
    v = values.ravel()
    return int(v.argmax()) if np.sum(abs(v-v.max())<=1.e-10)==1 else -1


def position(target: tuple, p: np.ndarray) -> dict:
    """Separate the hidden name, the new sign and the joint hypothesis."""
    task, _, axis, _, sign = target
    meaning = divmod(task,3)[axis]
    side = int(sign<0)
    return dict(meaning=winner(p.sum(0)), side=winner(p.sum(1)), joint=winner(p),
                actual=float(p[:,meaning].sum()), joint_actual=float(p[side,meaning]),
                top=float(p.max()))


class Short(base.prior.Clerk):
    """Use immutable ordinary arrays for completed lessons, with independent source tracking."""

    def __init__(self, mode: str, lessons: list):
        super().__init__(mode,lessons)
        self.credit = UNIFORM.copy()
        self.errors = {}
        self.source_history = []
        self.counts['kernel_checks'] = 0

    def memory(self) -> int:
        return 384*((len(self.archives)+5)//6)+24*int(self.mode!='solo')

    def accuracy(self, name: str, a, b) -> None:
        gap = float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
        check(gap<=1.e-10, f'{name} disagreement {gap}')
        self.errors[name] = max(gap, self.errors.get(name,0.))

    def begin(self, index: int) -> None:
        self.key = self.tasks[index][1]
        self.cards, self.plasticity = [], []
        if self.mode=='solo':
            start = UNIFORM.copy()
        else:
            marginals = [row[0].sum(0) for j,row in enumerate(self.archives)
                         if self.tasks[j][1]==self.key]
            latest = marginals[-1] if marginals else UNIFORM
            earlier = np.mean(marginals[:-1],axis=0) if len(marginals)>1 else UNIFORM
            self.credit = .85*self.credit+.05
            self.start = self.credit.copy()
            self.init = np.stack([np.r_[m,m]/2 for m in (latest,earlier,UNIFORM)])
            self.parallel = self.init.copy()
            self.kernel = np.eye(6)
            self.factors = []
            start = (self.credit@self.init).reshape(2,3).sum(0)
        self.names[self.key] = start
        self.trace = [np.stack((start,start))*.5]
        self.verify()

    def update(self, row: np.ndarray, record: list) -> None:
        """Six observations as hidden hypotheses, with movement after emission."""
        super().update(row,record)
        check(winner(self.trace[0].sum(0))==winner(self.trace[1].sum(0)), 'answer one changed meaning')
        if self.mode=='solo':
            return
        # Forward evolution: row probabilities act on emission then a stochastic transition.
        q = .03+.94/(1.+np.exp(-12*np.r_[row,-row]))
        self.factors.append(q)
        self.kernel = self.kernel@(q[:,None]*SMOOTH)
        current = self.parallel*q
        probability = current.sum(1)
        self.parallel = (current/probability[:,None])@SMOOTH
        self.credit *= probability
        self.credit /= self.credit.sum()
        # Reverse update is computed independently from the stored factors. The learner
        # routine is called only for comparison with the full matrix, never for decisions.
        v = np.ones(6)
        for factor in reversed(self.factors):
            v = factor*(.997*v+.0005*v.sum())
        from mqr.studies.tide43_adjoint import evidence
        self.accuracy('backward_full',v,self.kernel.sum(1))
        self.accuracy('stored_adjoint',evidence(self.cards),self.kernel.sum(1))
        propagated = self.init@self.kernel
        self.accuracy('source_post',self.parallel,propagated/propagated.sum(1,keepdims=True))
        mass = self.start*(self.init@v)
        self.accuracy('forward_credit',self.credit,mass/mass.sum())
        self.accuracy('mixed_post',self.credit@self.parallel,self.trace[-1].ravel())
        if len(self.cards)==1:
            self.accuracy('first_credit',self.credit,self.start)
        self.counts['kernel_checks'] += 1

    def seal(self, record: dict) -> None:
        check(2<=len(self.cards)<=4, 'query budget')
        if self.mode!='solo':
            self.accuracy('logged_start',self.start,record['start'])
            self.accuracy('logged_end',self.credit,record['end'])
            self.source_history.append(dict(start=self.start.tolist(),end=self.credit.tolist()))
        super().seal(record)


def decide(x: np.ndarray, points: list, clerk: Short, review: bool, idx: int) -> tuple:
    """Independently maximize the expected posterior KL before buying any answer."""
    if review:
        pair, score, buy = 0, 0., False
        weights = clerk.recall(idx)[0]
    else:
        p = clerk.trace[-1]
        weights = p[0]-p[1]
        right = .5+.47*np.tanh(6*(x[R]-x[L]))
        probs = np.stack((right,1.-right),axis=1)
        avg = (probs*p).sum((1,2))[:,None,None]
        bits = probs*np.log(probs/avg)+(1.-probs)*np.log((1.-probs)/(1.-avg))
        gains = np.maximum(0.,(p*bits).sum((1,2)))
        best = int(np.argmax(np.round(gains,10)))
        score = float(gains[best])
        count = len(clerk.cards)
        buy = count<2 or (count<4 and round(float(p.max()),12)<.80)
        pair = best if buy else 0
    a,b = int(L[pair]),int(R[pair])
    gap = float(weights@(x[b]-x[a]))
    act = int(gap>1.e-12 or (abs(gap)<=1.e-12 and points[b]<points[a]))
    return a,b,act,score,buy


def game(seed: int, clerk: Short, logged: dict, index: int, style: int, review: bool, offset: int,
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
        a,b,act,score,buy = decide(x,points,clerk,review,index)
        check(event['points']==points and event['ij']==[a,b] and event['buy'] is buy
              and abs(score-event['gain'])<1.e-9 and act==event['act']
              and points[(a,b)[act]]==action, 'prequential decision')
        if buy:
            check(offset+k==len(clerk.cards), 'payment after a stop')
        board.play(action)
        clerk.counts['actions'] += 1
        receipt = buy or review
        calls = (1+int(clerk.tasks[index][0]>=3))*int(receipt)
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


def ledger(seed: int, mode: str, record: dict, exam: set, checked: set, shift_solo: bool=False) -> Short:
    clerk = Short(mode,tasks(seed,mode=='shift' or shift_solo))
    rng = random.Random(f'stream42/{seed}')
    check(len(record['lessons'])==9 and len(record['games'])==21, 'course count')
    for i in range(9):
        clerk.begin(i)
        for offset,style in enumerate(rng.sample(range(3),2)):
            game(seed, clerk, record['games'][clerk.counts['games']], i,style,False,offset*8,exam,checked)
        clerk.seal(record['lessons'][i])
        if i%3==2:
            game(seed,clerk,record['games'][clerk.counts['games']],i//3,rng.randrange(3),True,0,exam,checked)
    if shift_solo:
        check(mode=='solo', 'incorrect renaming')
        # A hypothetical mixture may change under renaming, though actual frozen recall cannot.
        record = dict(record,guard=dict(record['guard'],reversed=clerk.counts['wrong_half']))
    clerk.inspect(record)
    return clerk


def diagnose(clerk: Short, cases: tuple) -> tuple:
    """Classify ties separately. An incorrect answer is not necessarily an incorrect meaning."""
    rows,new,old = base.mark(clerk,cases)
    for i,(row,(post,_),task) in enumerate(zip(rows,clerk.posts,clerk.tasks,strict=True)):
        target, label, axis, _, sign = task
        truth = divmod(target,3)[axis]
        old_ids = [j for j in range(i) if clerk.tasks[j][1]==label]
        past = [divmod(clerk.tasks[j][0],3)[axis] for j in old_ids]
        row['target'] = truth
        row['label'] = label
        row['previous_truth'] = past
        row['previous_fit'] = [rows[j]['prefix'][-1]['meaning'] for j in old_ids]
        trace = [position(task,p) for p in post]
        row['prefix'] = trace
        row['steps'] = [float(np.linalg.norm(a-b)) for a,b in zip(post[:-1],post[1:],strict=True)]
        row['signed_target'] = truth+3*int(sign<0)
        row['credit'] = clerk.source_history[i] if clerk.source_history else None
        confident = [round(x['top'],12)>=.80 for x in trace]
        stop = next((j for j,v in enumerate(confident) if j>=2 and v),4)
        check(stop==row['paid'], 'incorrect confidence stop')
        check((trace[-1]['meaning']==truth)==bool(row['meaning']), 'meaning mismatch')
        check((trace[-1]['joint']==row['signed_target'])==bool(row['joint']), 'joint mismatch')
    parts = dict(rows=rows,events=clerk.counts,errors=clerk.errors,minimum=clerk.lowest,
                 peak=clerk.peak,end=clerk.memory())
    return parts,dict(hits=new,old=old,paid=np.array([r['paid'] for r in rows]))


def summarize(rows: list) -> dict:
    """Account for initially correct, wrong and tied names and any changes after question two."""
    metrics = {}
    def add(name,condition):
        metrics[name] = metrics.get(name,0)+int(condition)
    for r in rows:
        truth, target, n = r['target'], r['signed_target'], r['paid']
        q = r['prefix']
        first,second,end = (q[j]['meaning'] for j in (1,2,-1))
        prior = r['previous_truth'][-1] if r['previous_truth'] else None
        known = prior is not None and prior!=truth
        wrong = first>=0 and first!=truth
        confident = round(q[-1]['top'],12)>=.80
        add('n',1)
        add('paid',n)
        add('correct',r['correct'])
        add('passed',r['passed'])
        add('meaning_first',first==truth)
        add('wrong_first',wrong)
        add('tie_first',first<0)
        add('old_first',known and first==prior)
        add('old_second',known and second==prior)
        add('old_final',known and end==prior)
        add('meaning_second',second==truth)
        add('wrong_second',second>=0 and second!=truth)
        add('tie_second',second<0)
        add('meaning_final',end==truth)
        add('joint_final',q[-1]['joint']==target)
        add('side_first',q[1]['side']==int(r['sign']<0))
        add('side_second',q[2]['side']==int(r['sign']<0))
        add('wrong_to_right',wrong and second==truth)
        add('wrong_to_right_held',wrong and second==truth and end==truth)
        add('wrong_to_final',wrong and end==truth)
        add('wrong_to_right_pass',wrong and second==truth and r['passed'])
        add('old_to_right',known and first==prior and second==truth)
        add('old_to_final',known and first==prior and end==truth)
        add('first_tie_resolved',first<0 and second==truth)
        add('first_right_lost',first==truth and second!=truth)
        add('first_right_to_wrong',first==truth and second>=0 and second!=truth)
        add('first_right_final_lost',first==truth and end!=truth)
        add('second_right_lost',second==truth and end!=truth)
        add('late_rescue',second!=truth and end==truth)
        add('late_rescue_pass',second!=truth and end==truth and r['passed'])
        add('second_pass',r['trace'][2]>=34560)
        add('gain_pass',r['trace'][2]<34560 and r['passed'])
        add('loss_pass',r['trace'][2]>=34560 and not r['passed'])
        add('at_confidence',confident)
        add('confident_joint_error',confident and q[-1]['joint']!=target)
        add('confident_meaning_error',confident and end!=truth)
        add('confident_exam_fail',confident and not r['passed'])
        add('low_confidence_pass',not confident and r['passed'])
        for j in (2,3,4):
            add(f'stop_{j}',n==j)
    if rows:
        metrics['accuracy'] = metrics['correct']/(43200*len(rows))
        metrics['source_start'] = np.mean([r['credit']['start'] for r in rows],axis=0).tolist() if rows[0]['credit'] else []
        metrics['source_end'] = np.mean([r['credit']['end'] for r in rows],axis=0).tolist() if rows[0]['credit'] else []
        metrics['true_mass'] = [float(np.mean([r['prefix'][j]['actual'] for r in rows])) for j in (0,1,2,-1)]
    return metrics


def aggregate(learners: list, mode: str) -> dict:
    summary = base.prior.total(learners,mode)
    rows = [r for s in learners for r in s['arms'][mode]['rows']]
    members = [s['arms'][mode] for s in learners]
    errors = {k:max(s['errors'][k] for s in members) for k in members[0]['errors']}
    summary['errors'] = errors
    groups = dict(all=rows,early=[r for r in rows if r['index']<3], middle=[r for r in rows if 3<=r['index']<6],
                  late=[r for r in rows if r['index']>=6], repeated=[r for r in rows if r['index']>=3])
    groups.update({f'stop_{n}':[r for r in rows if r['paid']==n] for n in (2,3,4)})
    summary['recovery'] = {k:summarize(v) for k,v in groups.items()}
    return summary


def recovery(learners: list, mode: str) -> dict:
    """First-answer mistakes, excluding prior ties. Resample students, retaining all their courses."""
    n = len(learners)
    draws = np.random.default_rng(431902).multinomial(n,np.full(n,1./n),2500)
    weights = np.vstack([np.ones(n),draws])
    out = {}
    for label, span in [('middle',slice(3,6)),('late',slice(6,9)),('repeated',slice(3,9))]:
        group = [summarize(student['arms'][mode]['rows'][span]) for student in learners]
        def totals(key):
            return weights@np.array([x[key] for x in group])
        d = totals('wrong_first')
        if d[0]==0:
            out[label] = None
            continue
        eligible = d>0
        rates = {}
        for key in ('wrong_to_right','wrong_to_right_held','wrong_to_final'):
            x = totals(key)[eligible]/d[eligible]
            rates[key] = [float(x[0]),*np.percentile(x[1:],(2.5,97.5)).tolist()]
        out[label] = dict(eligible=int(d[0]), valid=int(eligible.sum())-1, rates=rates)
    return out


def audit(wait: int) -> dict:
    """Account for all 54 files. No paid queries and no network inference."""
    cases, exam, panel, ties = base.prepare()
    deadline = time.monotonic()+wait
    logs,items,all_arrays = {},{},{}
    keys = None
    for seed in SEEDS:
        checked, arms, arrays = set(),{},{}
        first = None
        for mode in MODES:
            source = DIR/f'{seed}_{mode}.json'
            while not source.exists():
                if time.monotonic()>=deadline:
                    raise FileNotFoundError(source)
                time.sleep(3)
            entry = json.loads(source.read_bytes())
            logs[source.name] = base.digest(source)
            check(entry['seed']==seed and entry['mode']==mode,'unexpected log')
            if keys is None:
                keys = entry['inputs']
                files = ('analysis/tide43_short_plan.md','mqr/studies/tide43_adjoint.py',
                         'mqr/studies/tide43_mixture.py','mqr/studies/tide43_short.py',
                         'experiments/tide43_short.py','experiments/tide43_switch.py')
                check(set(files)<=keys.keys(),'missing dependencies')
                base.validate_sources(keys,panel)
            check(entry['inputs']==keys,'mismatched learner sources')
            record = entry['record']
            clerk = ledger(seed,mode,record,exam,checked)
            arms[mode],arrays[mode] = diagnose(clerk,cases)
            if first is None:
                first = record['games'][:7]
            for a,b in zip(first,record['games'][:7],strict=True):
                check(a['history']==b['history'],'different early games')
                for x,y in zip(a['events'],b['events'],strict=True):
                    check(all(x[k]==y[k] for k in ('points','x','ij','act','buy','bit')),'early actions')
            np.testing.assert_array_equal(arrays[mode]['hits'][:3],arrays['stable']['hits'][:3])
            if mode=='solo':
                alternate = ledger(seed,mode,record,exam,checked,True)
                _,rerun = diagnose(alternate,cases)
                for channel in ('paid','hits','old'):
                    np.testing.assert_array_equal(arrays[mode][channel],rerun[channel])
        items[seed] = dict(arms=arms, distinct=len(checked))
        all_arrays[seed] = arrays
        print(seed,[(k,arms[k]['events']['teaching'],sum(r['passed'] for r in arms[k]['rows']))
                     for k in MODES],flush=True)
    base.validate_sources(keys,panel)
    for filename,expected in logs.items():
        check(base.digest(DIR/filename)==expected,'changed log')
    data = {m:{k:np.stack([all_arrays[s][m][k] for s in SEEDS]) for k in ('hits','paid','old')}
            for m in MODES}
    indices,paired = {},{}
    for env in ('stable','shift'):
        # The A bootstrap has two comparator slots. Use the first for reset and
        # the second for the opposite environment, pairing on original student IDs.
        pair = dict(bank=data[env],solo=data['solo'])
        indices[env] = {f'{env}_{m}_{k}':base.array_digest(x)
                        for m,d in pair.items() for k,x in d.items()}
        contrasts = base.draws(dict(pair,vote=data['shift' if env=='stable' else 'stable']))
        paired[env] = contrasts['solo']
        if env=='stable':
            paired['stable_minus_shift'] = contrasts['vote']
    members = [items[s] for s in SEEDS]
    sources = [Path(__file__), Path(base.__file__), Path(base.prior.__file__),
               base.PANEL, base.SPACE, base.MAPS, base.MAPS.with_suffix('.json')]
    return dict(arms={m:aggregate(members,m) for m in MODES},
                correction={m:recovery(members,m) for m in MODES},
                paired=paired, arrays=indices, logs=logs, students=items, ties=ties,
                sources={p.name:base.digest(p) for p in sources})


def compare(path: Path) -> None:
    """Compare exact count digests against separately published arrays and summary."""
    independent = json.loads(OUT.read_bytes())
    primary = json.loads(path.with_suffix('.json').read_bytes())
    check(primary['arrays']==base.digest(path),'main array checksum')
    for name,digest in independent['logs'].items():
        check(primary['sources'][str(DIR/name)]==digest,'primary log differs')
    with np.load(path,allow_pickle=False) as arrays:
        for env, entries in independent['arrays'].items():
            for name,sig in entries.items():
                a = arrays[name]
                check(a.dtype.kind in 'iu' and a.min()>=0 and a.max()<=360, 'count outside range')
                check(base.array_digest(a)==sig,name)
                print(name,a.shape)
            row = independent['paired'][env]
            check(row['checks']==primary[env]['gates']['solo'],env+' gates')
            for stage in ('all','late'):
                for k,v in row[stage].items():
                    np.testing.assert_allclose(v,primary[env]['difference']['solo'][stage][k],
                                               rtol=0.,atol=1.e-12)
            for arm,key in (('bank',env),('solo','solo')):
                a = independent['arms'][key]
                e = a['events']
                b = primary[env]['ledger'][arm]
                check(b['paid']==[e['teaching_correct'],e['teaching']]
                      and b['review']==[e['review_correct'],e['review']]
                      and b['calls']==e['teaching_calls']+e['review_calls']
                      and b['nonzero']==e['nonzero'] and b['peak']==a['peak'] and b['last']==a['end'],
                      'primary ledger')
                check(b['payments']==a['all']['ticket_hist'][1:4]
                      and b['guard']['checks']==e['checks'] and b['guard']['clips']==e['clips'],
                      'payment distribution or guard')
            print(env,'matched')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--wait',type=int,default=0)
    cli.add_argument('--compare',type=Path)
    args = cli.parse_args()
    if args.compare:
        compare(args.compare)
    else:
        result = audit(args.wait)
        output = json.dumps(result,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        if OUT.exists():
            check(json.loads(OUT.read_bytes())==json.loads(output),'changed independent result')
        else:
            with OUT.open('x') as f:
                f.write(output)
        print(result['correction'])
