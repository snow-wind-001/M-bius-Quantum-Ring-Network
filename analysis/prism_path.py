"""Re-evaluate the cold branch on exactly the purchased comparisons of the official policy."""
from concurrent.futures import ProcessPoolExecutor
import json
import random
import numpy as np

from experiments import prism_query as c, prism_floor as d
from experiments.loom_study import build, prefix, raw, panel, LAGS
from analysis.prism_score import FRESH, slices, interval, measures, average
from analysis.loom_score import first
from mqr.studies.loom_filter import Posterior, unit

DEST = c.FILE.with_name('prism_path.json')
FIELDS = ('first','stable','final','online')


def init(w,t):
    global W,X
    W,X = w,t


def shadow(job):
    seed,world,moves,questions = job
    report = []
    for j, (key,target,review) in enumerate(c.b.schedule(seed,world)):
        if review:
            continue
        estimator = Posterior(np.eye(12))
        states = [estimator.m.copy()]
        actual = []
        for g in range(2):
            board = prefix(random.Random(seed*1000+2*j+g))
            for event,q in zip(moves[j,g].tolist(),questions[j,g].tolist(),strict=True):
                u,v,chosen,white,buy,_ = event
                past = [board.move_history[-k] for k in LAGS]
                x = raw(board,[u,v],past) @ W
                actual.append((x @ estimator.m>0.)==(x @ target>0.))
                if buy:
                    a,b,label = q
                    y = unit(raw(board,[a,b],past) @ W)
                    assert int(y@target>0.)==label
                    estimator.update(y,label)
                    states.append(estimator.m.copy())
                board.play([u,v][chosen])
                board.play(white)
        curve = ((X@np.stack(states).T>0.)==(X@target>0.)[:,None]).mean(0)
        report.append((first(curve),first(curve,True),curve[-1],np.mean(actual)))
    return np.asarray(report)


def compare(module, name, exam, worlds):
    out = {}
    w,_ = build()
    t = panel(exam,1024)@w
    with np.load(module.FILE,allow_pickle=False) as z, ProcessPoolExecutor(
            max_workers=2,initializer=init,initargs=(w,t)) as work:
        assert json.loads(str(z['inputs']))==module.lock()
        for world in worlds:
            a = world+'_'+name+'_'
            main = measures(z,a)
            cold = measures(z,world+'_coldpick_')
            jobs = list(zip(module.SEEDS,[world]*len(module.SEEDS),z[a+'moves'],z[a+'request'],strict=True))
            fixed = np.stack(list(work.map(shadow,jobs)))
            out[world] = {}
            for k,mask in slices(module.SEEDS,world).items():
                section = {}
                for i,f in enumerate(FIELDS):
                    read = average(main[f]-fixed[:,:,i],mask)
                    path = average(fixed[:,:,i]-cold[f],mask)
                    total = average(main[f]-cold[f],mask)
                    np.testing.assert_allclose(read+path,total,atol=1.e-13)
                    section[f] = dict(read=interval(read),path=interval(path),total=interval(total))
                out[world][k] = section
                if k in ('whole','shock'):
                    print(name,world,k,{label:np.round(x,3).tolist() for label,x in section['stable'].items()})
    return out


if __name__=='__main__':
    outcome = dict(C=compare(c,'active',330023,c.WORLDS),D=compare(d,'floor',330024,('break',)))
    if DEST.exists():
        assert json.loads(DEST.read_text())==outcome
    else:
        DEST.write_text(json.dumps(outcome,allow_nan=False)+'\n')
