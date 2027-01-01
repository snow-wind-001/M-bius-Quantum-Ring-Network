"""One student through eight roots, 64 new tasks, eight nulls and eight revisits."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import random
from time import perf_counter

import numpy as np

from analysis.sail_summary import paired
from experiments.delta_scale_text import OUT as KEYS
from experiments.keel_play import menu, closest, questions
from experiments.shore_study import DATA, PAIRS, ROOT, TEXT, digest
from mqr.go import GoBoard
from mqr.studies.estuary_agent import Student

PLAN = ROOT/'analysis/estuary_plan.md'
OUT = DATA/'estuary_study.json'
ARMS = ('joint','fixed','local','cold')
SEEDS = range(21001,21033)


def curriculum(seed: int, names: list) -> list:
    """Teacher only. Return (role, phrase, polarity, private map, name, section)."""
    rng = random.Random(seed*47001)
    names = rng.sample(names,80)
    def assign(role,rule,section):
        pair,side = rng.choice(PAIRS),rng.randrange(2)
        return role,pair[side],side,rule,names.pop(),section
    def perm():
        return np.array(rng.sample(range(8),8))
    roots = [perm() for _ in range(8)]
    pairs = rng.sample([(i,j) for i in range(8) for j in range(8)],40)
    start = [assign('root',x,-1) for x in roots]
    tasks = start.copy()
    for phase,n in enumerate((12,4,4,12)):
        roles = ['reuse']*n+['exception']*2+['iid','perm']*((14-n)//2)+['noise']*2
        rng.shuffle(roles)
        for role in roles:
            if role in ('reuse','exception'):
                i,j = pairs.pop()
                x = roots[j][roots[i]]
                if role=='exception':
                    r = rng.randrange(8)
                    x[r] = (x[r]+rng.randint(1,7))%8
            elif role=='noise':
                x = None
            else:
                x = perm() if role=='perm' else np.array(rng.choices(range(8),k=8))
            tasks.append(assign(role,x,phase))
    tasks.extend(('return',t,s,x,w,4) for _,t,s,x,w,_ in rng.sample(start,8))
    return tasks


def exam(response: np.ndarray, votes: np.ndarray, target: np.ndarray, far: int) -> float:
    values = (.5+.5*response@(2.*votes.T-1.)).round(10)
    return float(((values>.5)==(votes.T[target]^far)).mean())


def lesson(p: Student, j: int, task: tuple, seed: int, keys: dict, raw: dict, panel: np.ndarray) -> dict:
    role,text,far,rule,name,phase = task
    start = perf_counter()
    old = name in p.bank.locations
    p.activate(name,keys[name],text,raw[text])
    had = p.current.state.positive
    cost = perf_counter()-start
    def score():
        return exam(p.response(),panel,rule,far)
    tests = [] if rule is None else [score()]
    regular = paid = audit = 0
    seal = 0 if old else None
    trace = bytearray()
    margins = []
    for game in range(1 if role=='return' else 2):
        b = GoBoard(10)
        p.clear_board()
        base = seed*100000+j*1000+game*300
        rng = random.Random(base)
        for _ in range(8):
            u = menu(b,rng,1)[0]
            b.play(u)
            p.observe(u)
        for k in range(32):
            if k%16==0:
                order = [rng.sample(range(8),8) for _ in range(2)]
            ask = k%2==0 and not p.done
            i = order[k%2][k%16//2]
            points = menu(b,random.Random(base+k*2+1),12 if ask else 2)
            before = perf_counter()
            q = p.ask(i,points,teach=ask)
            cost += perf_counter()-before
            address = rng.randrange(8) if rule is None else int(rule[q.index])
            flip = rng.random()<.06
            ok = q.choice==(closest(b.move_history,q.pair,address)^far)
            move = q.pair[q.choice]
            b.play(move)
            reply = menu(b,random.Random(base+k*2+2),1)[0]
            b.play(reply)
            before = perf_counter()
            p.observe(move)
            p.observe(reply)
            p.settle(bool(ok^flip) if ask else None)
            cost += perf_counter()-before
            if k%2:
                regular += ok
            if ask:
                paid += 1
                audit += int(q.reason=='audit')
                if p.committed and seal is None:
                    seal = paid
                if rule is not None:
                    tests.append(score())
            trace.extend([q.index,*q.pair,move,reply,int(ask),int(ok),int(flip)])
        b.play(100)
        b.play(100)
        if not b.game_over or len(b.move_history)!=74:
            raise ArithmeticError('Incomplete game')
        margins.append(b.score()['margin_black'])
    info = dict(role=role,phase=phase,name=name,paid=paid,audit=audit,initial=had,
                polarity=p.current.state.positive,meaning=int((p.current.state.positive<.5)==bool(far)),
                prior_correct=int((raw[text]<0)==bool(far)),online=regular/(16*len(margins)),
                ms=1000*cost,admit=int(p.committed),seal=seal,woke=int(old),done=int(p.done),
                transfer=float(p.current.state.paths.sum()),log_ratio=p.current.log_ratio,
                margins=margins,trace=sha256(trace).hexdigest())
    if tests:
        info.update(exam=tests,n80=next((i for i,s in enumerate(tests) if s>=.8),33),
                    sustained=next((i for i in range(len(tests)) if min(tests[i:])>=.8),33),
                    miss=int(max(tests)<.8),below=int(tests[-1]<.8),end=tests[-1])
    return info


def retention(p: Student, frozen: dict) -> float:
    error = 0.
    for b in p.bank.blocks:
        expected = np.stack([frozen[k].ravel() for k in b.names])
        w = b.matrix
        if w is None:
            w,_ = p.bank._fit(b.keys,p.bank.references(b.names))
        error = max(error,float(np.abs(b.keys@w.T-expected).max()))
    if error>1.e-8:
        raise ArithmeticError('Old response drift')
    return error


def sequence(seed: int, arm: str, keys: dict, raw: dict, tasks: list, panel: np.ndarray,
             *, factory=Student, fifo: bool = False) -> dict:
    p = factory('joint' if arm=='cold' else arm,fifo=fifo)
    lessons,frozen,errors = [],{},[]
    for j,t in enumerate(tasks):
        if j<8 and arm=='cold':
            continue
        v = lesson(p,j,t,seed,keys,raw,panel)
        if p.committed:
            frozen[p.active] = p.response().copy()
        if j==7 or (j-7)%18==0 or j==len(tasks)-1:
            errors.append(retention(p,frozen))
        lessons.append(v)
    if sum(t['paid'] for t in lessons)!=p.paid or p.trial_steps+p.bank.updates!=p.paid:
        raise ArithmeticError('Incomplete bill')
    return dict(lessons=lessons,paid=p.paid,blocks=len(p.bank.blocks),wakes=p.bank.wakes,
                sleeps=p.bank.sleeps,admissions=p.allocations,reclaimed=p.rejected,errors=errors,
                drift=p.bank.max_drift,step=p.bank.path,updates=p.bank.updates,
                trial_path=p.trial_path,trial_steps=p.trial_steps,payload=p.payload(),moves=p.steps)


def setup(seed: int) -> tuple:
    keys = json.loads(KEYS.read_text())['keys']
    raw = json.loads(TEXT.read_text())['margins']
    panel = np.array([v for _,_,v in questions(seed+210000)])
    return keys,raw,curriculum(seed,list(keys)),panel


def run(seed: int) -> tuple:
    args = setup(seed)
    data = {a:sequence(seed,a,*args) for a in ARMS}
    print(seed,flush=True)
    return seed,data


def metrics(r: dict) -> dict:
    lessons = r['lessons']
    exams = [t for t in lessons if t['phase'] in range(4) and t['role']!='noise']
    a = dict(total=sum(t['paid'] for t in lessons if t['phase']<4),retotal=r['paid'],
             prior=sum(t['paid'] for t in lessons if t['phase']<0),size=sum(r['payload'].values()),
             blocks=r['blocks'],wakes=r['wakes'],updates=r['updates'],steps=r['step'],trials=r['trial_steps'],
             trial_steps=r['trial_path'],reclaimed=r['reclaimed'])
    for label,row in [('all',exams)]+[(name,[t for t in lessons if t['role']==name])
              for name in ('noise','reuse','iid','perm','exception','return')]+[
              ('phase'+str(i),[t for t in exams if t['phase']==i]) for i in range(4)]:
        for field in ('online','paid','admit','audit','n80','miss','sustained','below','end','woke',
                      'meaning','prior_correct','done','transfer','ms'):
            if field in row[0]:
                a[label+'_'+field] = float(np.mean([v[field] for v in row]))
    return a


def summary(rows: dict) -> dict:
    arms = list(next(iter(rows.values())))
    people = {a:[metrics(r[a]) for r in rows.values()] for a in arms}
    key = list(people[arms[0]][0])
    mean = {a:{k:np.mean([d[k] for d in group]) for k in key} for a,group in people.items()}
    delta = {a:{k:paired([x[k]-y[k] for x,y in zip(people[arms[0]],people[a],strict=True)])
                for k in key} for a in arms[1:]}
    return dict(mean=mean,delta=delta)


def main() -> None:
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = dict(pool.map(run,SEEDS))
    data = dict(plan=digest(PLAN),keys=digest(KEYS),text=digest(TEXT),
                summary=summary(rows),rows=rows)
    OUT.write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
