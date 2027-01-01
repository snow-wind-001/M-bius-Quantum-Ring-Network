"""E39D independent replication, reciprocal transfer and direct table control."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from analysis import sound39_score as ref
from analysis.estuary38_stats import summarize
from experiments import sound39_confirm as run, sound39_confirm_panel as panel, sound39_life_panel
from mqr.studies.sound39_student import require

OUT = run.env.DATA/'sound39_confirm_score.json'
NPZ = OUT.with_suffix('.npz')
EXTRA = ('same','static','free','no_field')
ALL = (*run.ARMS,*EXTRA,'cross')


def marks(chunk: tuple) -> list:
    seeds,keys = chunk
    exam = ref.build_exam(panel.load())
    lang = run.env.lang.load()
    results = []
    for seed in seeds:
        tasks = run.scene.tasks(seed)
        words = [t[1] for t in tasks]
        logs = run.run.load(seed,keys,run.DIR)
        traces = {name:ref.Capture(name,words) for name in ALL}
        for arm in run.ARMS:
            def record(*args):
                for k in (arm,*(EXTRA if arm=='bank' else ('cross',))):
                    traces[k].record(*args)
            run.rollout(seed,arm,saved=logs[arm],observer=record)
            for game in logs[arm]['games']:
                ref.verify_game(game,exam)
        direct = ref.Capture('bank',words)
        run.rollout(seed,'bank',saved=logs['bank'],direct=True,observer=direct.record)
        for a,b in zip(direct.paths+direct.archive,traces['bank'].paths+traces['bank'].archive,strict=True):
            np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-8)
        for a,b in zip(logs['bank']['games'][:2],logs['solo']['games'][:2],strict=True):
            require(a['history']==b['history'],'different initial boards')
            for left,right in zip(a['events'],b['events'],strict=True):
                require(all(left[k]==right[k] for k in ('points','ij','act','buy','bit')),'first course')
        row = {m:ref.mark(v,tasks,exam,lang) for m,v in traces.items()}
        np.testing.assert_array_equal(row['bank']['hits'][0],row['solo']['hits'][0])
        results.append(row)
        print(seed,flush=True)
    return results


def main() -> None:
    keys = run.inputs()
    exam = ref.ref.make_exam(panel.load())
    for earlier in (ref.ref.make_exam(),ref.ref.make_exam(run.scene.load()),
                    ref.ref.make_exam(ref.panel.load()),ref.ref.make_exam(sound39_life_panel.load())):
        require(not earlier[-1].intersection(exam[-1]),'exam overlap')
    with ProcessPoolExecutor(3) as pool:
        jobs = [(run.SEEDS[i:i+6],keys) for i in (0,6,12)]
        rows = [item for batch in pool.map(marks,jobs) for item in batch]
    arrays = {m:{k:np.stack([row[m][k] for row in rows]) for k in rows[0][m]} for m in ALL}
    result = summarize(arrays)
    result['gates'] = ref.ref.gates(result)
    result['gates']['field'] = (result['estimate']['no_field']['late']['end'][0]<.8 and
                                 result['difference']['no_field']['late']['end'][1]>0.)
    result['reciprocal'] = ref.paired({k:arrays[k] for k in ('bank','solo','same','cross')})
    logs = [run.run.load(seed,keys,run.DIR) for seed in run.SEEDS]
    result['ledger'] = {m:ref.account(logs,m) for m in run.ARMS}
    result['guards'] = {m:dict(zip(('registered','checks','breached'),a['guard'].sum(0).tolist()))
                        for m,a in arrays.items()}
    result['exam_states'] = len(exam[-1])
    result['cases'] = {str(s):ref.ref.digest(run.DIR/f'{s}.json') for s in run.SEEDS}
    result['exam'] = ref.ref.digest(panel.BANK)
    whole = {f'{m}_{k}':v for m,a in arrays.items() for k,v in a.items()}
    if NPZ.exists():
        with np.load(NPZ,allow_pickle=False) as z:
            for k,v in whole.items():
                np.testing.assert_array_equal(z[k],v)
    else:
        with NPZ.open('xb') as f:
            np.savez_compressed(f,**whole)
    result['arrays'] = ref.ref.digest(NPZ)
    if OUT.exists():
        require(json.loads(OUT.read_bytes())==result,'mismatched rerun')
    else:
        with OUT.open('x') as f:
            json.dump(result,f,indent=1,allow_nan=False)
    print(result['gates'])


if __name__=='__main__':
    main()
