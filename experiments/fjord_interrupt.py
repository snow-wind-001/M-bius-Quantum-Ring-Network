"""Interrupted learning. Half-lessons are full games, with unannounced returns."""
from concurrent.futures import ProcessPoolExecutor
import json
import random

import numpy as np

from experiments.estuary_study import DATA, ROOT, TEXT, KEYS, digest, lesson, retention, setup
from experiments.fjord_confirm import inspect, lifecycle, checks
from mqr.studies.fjord_memory import Learner, Diagnostic

PLAN = ROOT/'analysis/fjord_interrupt_plan.md'
OUT = DATA/'fjord_interrupt.json'
SEEDS = range(22301,22333)
ARMS = ('joint','cold','queue','four','local')


class Four(Learner):
    """The warm four-draft benchmark shares the exact question rule and transfer model."""
    def activate(self, *args) -> None:
        Diagnostic.activate(self,*args)
        self.prior_bytes = b''
        self.peak_drafts = max(self.peak_drafts,self.draft_size())

    def _old(self) -> list:
        return Diagnostic._old(self)


def merge(first: dict, second: dict, role: str) -> dict:
    t = dict(second,role=role,online=.5*(first['online']+second['online']),
             margins=first['margins']+second['margins'],trace=[first['trace'],second['trace']],
             initial=first['initial'],first_paid=first['paid'],first_admit=first['admit'])
    for key in ('paid','ms','audit'):
        t[key] = first[key]+second[key]
    if role!='noise':
        before,after = first['exam'],second['exam']
        a,b = before[-1],after[0]
        curve = before+after
        index = list(range(len(before)))+[len(before)-1+i for i in range(len(after))]
        t.update(entered=a,returned=b,interruption=max(0.,a-b),exam=curve,
                 n80=next((n for n,v in zip(index,curve) if v>=.8),33),
                 sustained=next((n for i,n in enumerate(index) if min(curve[i:])>=.8),33),
                 miss=int(max(curve)<.8))
    return t


def sequence(seed: int, arm: str, keys: dict, raw: dict, tasks: list, panel: np.ndarray, *, factory=None) -> dict:
    p = factory() if factory is not None else (Four if arm=='four' else Learner)('local' if arm=='local' else 'joint',priority=arm!='queue')
    lessons,frozen,errors = [],{},[]
    def play(i,j,half=False):
        item = tasks[i]
        # E21 uses its 'return' mode for a single complete 74-move game.
        if half:
            item = ('return',*item[1:])
        t = lesson(p,j,item,seed,keys,raw,panel)
        if p.committed:
            frozen[p.active] = p.response().copy()
        return t
    if arm!='cold':
        lessons.extend(play(i,i) for i in range(8))
    rng = random.Random(seed*100003)
    for start in range(8,80,9):
        order = list(range(start,start+9))
        first = {i:play(i,i,True) for i in order}
        rng.shuffle(order)
        for i in order:
            remembered = tasks[i][4] in (p.bank.stats.keys() | p.drafts.keys() | p.standby.keys())
            q = merge(first[i],play(i,100+i,True),tasks[i][0])
            q['present'] = int(remembered)
            if remembered and q.get('interruption',0)>0:
                raise AssertionError('Unfaithful recovery')
            lessons.append(q)
        errors.append(retention(p,frozen))
    lessons.extend(play(i,i) for i in range(80,88))
    errors.append(retention(p,frozen))
    if sum(t['paid'] for t in lessons)!=p.paid or p.trial_steps+p.bank.updates!=p.paid:
        raise ArithmeticError('Incomplete bill')
    r = dict(lessons=lessons,paid=p.paid,blocks=len(p.bank.blocks),wakes=p.bank.wakes,
             sleeps=p.bank.sleeps,admissions=p.allocations,reclaimed=p.rejected,errors=errors,
             drift=p.bank.max_drift,step=p.bank.path,updates=p.bank.updates,
             trial_path=p.trial_path,trial_steps=p.trial_steps,payload=p.payload(),moves=p.steps,
             memory=lifecycle(p))
    r['final'] = inspect(p,r,tasks,panel)
    return r


def run(seed: int) -> tuple:
    args = setup(seed)
    group = {arm:sequence(seed,arm,*args) for arm in ARMS}
    print(seed,flush=True)
    return seed,group


def analysis(rows: dict) -> dict:
    from analysis.sail_summary import paired
    out = checks(rows)
    extra = {}
    for arm in ARMS:
        results = []
        for group in rows.values():
            r = group[arm]
            x = [t for t in r['lessons'] if t['phase'] in range(4) and t['role']!='noise']
            data = {k:np.mean([t[k] for t in x]) for k in
                    ('entered','returned','interruption','present','first_admit','first_paid')}
            data.update({k:r['memory'][k] for k in ('peak_drafts','packed','evictions','resumed')})
            data['forgotten'] = r['final']['lost']
            data['retained'] = r['final']['end']
            data['null'] = sum(t['admit'] for t in r['lessons'] if t['role']=='noise')
            results.append(data)
        extra[arm] = {k:np.array([d[k] for d in results]) for k in results[0]}
    out['breaks'] = {a:{k:np.mean(v) for k,v in values.items()} for a,values in extra.items()}
    out['vs'] = {a:{k:paired(extra['joint'][k]-v) for k,v in values.items()}
                 for a,values in extra.items() if a!='joint'}
    return out


def main() -> None:
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = dict(pool.map(run,SEEDS))
    data = dict(plan=digest(PLAN),keys=digest(KEYS),text=digest(TEXT),summary=analysis(rows),rows=rows)
    OUT.write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
