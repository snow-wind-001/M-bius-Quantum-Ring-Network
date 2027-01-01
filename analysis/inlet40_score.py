"""E40A replay, independent exams, and predeclared primary and stop comparisons."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from analysis import sound39_score as scoring
from analysis.estuary38_stats import summarize
from experiments import inlet40_run as run, inlet40_panel as panel, sound39_confirm_panel, sound39_life_panel
from mqr.studies.inlet40_student import ARMS, require

OUT = run.env.DATA/'inlet40_score.json'
NPZ = OUT.with_suffix('.npz')
CONTROLS = dict(bank=('same','free'),solo=('cross',))


def stop_gates(stats: dict, control: str) -> dict:
    """Full-period 95% marginal intervals, including failed courses at time 17."""
    d = stats['difference'][control]['all']
    return dict(bill=stats['cumulative'][control][-1][2]<0.,
                accuracy=d['end'][1]>-.01,held=d['held'][1]>=-.05-1.e-12,
                retain=d['worst'][2]<.005,stable=d['stable'][2]<1.)


def histories(seed: int, logs: dict) -> dict:
    """All active arms act independently. Only shadows consume another learner's feedback."""
    words = [r[1] for r in run.env.curriculum(seed)]
    result = {k:scoring.Capture(k,words) for k in ('same','free','cross')}
    for arm in ARMS:
        official = scoring.Capture('solo' if arm in ('solo','reset') else 'bank',words)
        result[arm] = official

        def record(*args):
            official.record(*args)
            for k in CONTROLS.get(arm,()):
                result[k].record(*args)

        run.rollout(seed,arm,saved=logs[arm],observer=record)
    direct = scoring.Capture('bank',words)
    run.rollout(seed,'bank',saved=logs['bank'],direct=True,observer=direct.record)
    for section in ('paths','archive'):
        for a,b in zip(getattr(direct,section),getattr(result['bank'],section),strict=True):
            np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-8)
    return result


def marks(chunk: tuple) -> list:
    seeds,keys = chunk
    exam = scoring.build_exam(panel.load())
    lang = run.env.lang.load()
    results = []
    for seed in seeds:
        tasks = run.scene.tasks(seed)
        logs = run.run.load(seed,keys,run.DIR)
        traces = histories(seed,logs)
        for arm in ARMS:
            for game in logs[arm]['games']:
                scoring.verify_game(game,exam)
        row = {m:scoring.mark(t,tasks,exam,lang) for m,t in traces.items()}
        for a,b in [('bank','solo'),('keep','reset')]:
            np.testing.assert_array_equal(row[a]['hits'][0],row[b]['hits'][0])
        for t in row.values():
            np.testing.assert_array_equal(t['hits'][:,0],row['bank']['hits'][:,0])
        results.append(row)
        print(seed,flush=True)
    return results


def save(out: Path, result: dict, arrays: dict) -> None:
    """Write immutable result pairs, asserting equality on reruns."""
    path = out.with_suffix('.npz')
    whole = {f'{m}_{k}':v for m,a in arrays.items() for k,v in a.items()}
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            require(set(z.files)==set(whole),'different arms')
            for k,v in whole.items():
                np.testing.assert_array_equal(z[k],v)
    else:
        with path.open('xb') as f:
            np.savez_compressed(f,**whole)
    result['arrays'] = scoring.ref.digest(path)
    if out.exists():
        require(json.loads(out.read_bytes())==result,'mismatched rerun')
    else:
        with out.open('x') as f:
            json.dump(result,f,indent=1,allow_nan=False)


def main() -> None:
    keys = run.inputs()
    exam = scoring.ref.make_exam(panel.load())
    for load in (run.base.judge.load,run.scene.load,scoring.panel.load,
                 sound39_life_panel.load,sound39_confirm_panel.load):
        earlier = scoring.ref.make_exam(load())
        require(not earlier[-1].intersection(exam[-1]),'exam overlap')
    with ProcessPoolExecutor(3) as pool:
        jobs = [(run.SEEDS[i:i+6],keys) for i in (0,6,12)]
        rows = [item for batch in pool.map(marks,jobs) for item in batch]
    arrays = {m:{k:np.stack([row[m][k] for row in rows]) for k in rows[0][m]} for m in rows[0]}
    result = summarize(arrays)
    result['gates'] = scoring.ref.gates(result)
    result['stop_gates'] = {m:stop_gates(result,m) for m in ('keep','cap')}
    result['reciprocal'] = scoring.paired({k:arrays[k] for k in ('bank','solo','same','cross')})
    logs = [run.run.load(seed,keys,run.DIR) for seed in run.SEEDS]
    result['ledger'] = {m:scoring.account(logs,m) for m in ARMS}
    result['guards'] = {m:dict(zip(('registered','checks','breached'),a['guard'].sum(0).tolist()))
                        for m,a in arrays.items()}
    result['exam_states'] = len(exam[-1])
    result['cases'] = {str(s):scoring.ref.digest(run.DIR/f'{s}.json') for s in run.SEEDS}
    result['exam'] = scoring.ref.digest(panel.BANK)
    save(OUT,result,arrays)
    print(result['gates'],result['stop_gates'])


if __name__=='__main__':
    main()
