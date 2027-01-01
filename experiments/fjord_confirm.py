"""Protected joint learning with capped provisional storage on 96 fresh Go streams."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from analysis.sail_summary import paired
from experiments.estuary_confirm import analysis, check_final
from experiments.estuary_study import DATA, ROOT, TEXT, KEYS, digest, setup, sequence
from mqr.studies.fjord_memory import Learner, Diagnostic, restore, policy

PLAN = ROOT/'analysis/fjord_confirm_plan.md'
OUT = DATA/'fjord_confirm.json'
SEEDS = range(22201,22297)


def lifecycle(p: Learner) -> dict:
    return {k:getattr(p,k) for k in ('packed','resumed','evictions','peak','peak_drafts','released',
                                    'denied','verified','offers')} | dict(frozen=len(p.frozen),
                                                                        paused=len(p.standby))


def inspect(p: Learner, row: dict, tasks: list, panel: np.ndarray) -> dict:
    """Inspect every retained draft, deployed table and readout in the final state."""
    retained = 0
    for w,record in p.standby.items():
        k,t,_ = restore(p.decode(record),p.lesson_type)
        p.drafts[w] = k,t
        retained += any(v['name']==w and v['phase'] in range(4) and v['role']!='noise'
                        for v in row['lessons'])
    for name,code in p.frozen.items():
        p.bank.wake(name)
        if code!=policy(p.bank.read()):
            raise ArithmeticError('Compiled policy changed')
    result = check_final(p,row,tasks,panel)
    for w in p.standby:
        del p.drafts[w]
    result.update(standby=retained)
    return result


def run(seed: int, fifo: bool = False) -> tuple:
    args = setup(seed)
    results = {}
    for arm in ('joint','cold','prior'):
        p = Diagnostic(fifo=fifo) if arm=='prior' else Learner(fifo=fifo)
        row = sequence(seed,arm,*args,factory=lambda *x,**kw:p)
        if arm!='prior':
            row['memory'] = lifecycle(p)
            row['final'] = inspect(p,row,args[2],args[3])
        else:
            row['final'] = check_final(p,row,args[2],args[3])
        results[arm] = row
    print(seed,flush=True)
    return seed,results


def checks(rows: dict) -> dict:
    data = analysis(rows)
    for arm in ('joint','cold'):
        group = [r[arm]['memory'] for r in rows.values()]
        data['extra']['memory_'+arm] = {k:np.mean([v[k] for v in group]) for k in group[0]}
    for arm in list(next(iter(rows.values())))[1:]:
        numbers = []
        for r in rows.values():
            def measure(name):
                current = r[name]
                lessons = [t for t in current['lessons'] if t['role'] in ('iid','perm')]
                d = {k:np.mean([t[k] for t in lessons]) for k in ('miss','below','paid','online','end')}
                return d | {'retained_score':current['final']['end'],'lost':current['final']['lost']}
            a,b = measure('joint'),measure(arm)
            numbers.append({k:a[k]-b[k] for k in a})
        data['extra']['safety_'+arm] = {k:paired([x[k] for x in numbers]) for k in numbers[0]}
    return data


def main() -> None:
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows = dict(pool.map(run,SEEDS))
    report = dict(plan=digest(PLAN),keys=digest(KEYS),text=digest(TEXT),rows=rows,summary=checks(rows))
    OUT.write_text(json.dumps(report,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
