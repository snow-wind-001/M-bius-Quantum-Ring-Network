"""Additional controlled contrasts on exactly the same E32C paid observations."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analysis.loom_ablate import BLOCKS, TARGET, summarize
from experiments.loom_ablate import WORLDS, a, c, first, receipts
from mqr.go import GoBoard
from mqr.studies.loom_ablate import DirectionControl, scrambled
from mqr.studies.loom_words import LAGS

DEST = TARGET.with_name('loom_ablate_replay.json')
PLAN = c.ROOT/'analysis/loom_ablate_replay_plan.md'


def replay(seed: int, environment: str, rows: dict) -> np.ndarray:
    normal = a.FEATURE['semantic']
    agents = [DirectionControl(normal,False,True),DirectionControl(normal,True,True),
              DirectionControl(scrambled(normal,seed),False,True)]
    results = []
    for (key,w,old,_),row in zip(c.schedule(seed,environment),rows['lessons'],strict=True):
        for s in agents:
            assert s.listen(key) != old
        states = [[s.w.copy() for s in agents]]
        correct = np.zeros(3,dtype=int)
        for game in row['rounds']:
            board = GoBoard(10)
            for point in game['pre']:
                board.play(point)
            for p,q,action,reply,buy,hit,_ in game['steps']:
                x = a.raw(board,[p,q],[board.move_history[-k] for k in LAGS]) @ a.WHITE
                forecasts = [s.propose(key,x,bool(buy)) for s in agents]
                assert all(v[1] == bool(buy) for v in forecasts) and forecasts[0][0] == action
                answer = action if hit else 1-action
                assert answer == int(x@w > 0.)
                for i,(agent,forecast) in enumerate(zip(agents,forecasts)):
                    success = bool(forecast[0] == answer)
                    correct[i] += int(success)
                    agent.settle(success if buy else None)
                if buy:
                    states.append([s.w.copy() for s in agents])
                board.play((p,q)[action])
                board.play(reply)
            board.play(100)
            board.play(100)
            assert board.game_over
        if old:
            assert len(states) == 1
            continue
        assert agents[0].transfer[-1][1:] == agents[1].transfer[-1][1:]
        scores = (np.stack(states) @ a.EXAM.T > 0) == (a.EXAM@w > 0)
        count = scores.sum(2)
        assert count[:,0].tolist() == row['curve'] and correct[0] == receipts(row)[1]
        metrics = []
        for i in range(3):
            curve = count[:,i]/1024.
            n = first(curve)
            metrics.append([len(curve)-1,n,first(curve,True),count[-1,i],correct[i],n==33,
                            curve[-1]<.8,*agents[i].transfer[-1][1:]])
        results.append(metrics)
    return np.swapaxes(np.array(results,dtype=float),0,1)


def worker(item: tuple) -> list:
    seed, rows = item
    return [replay(seed,world,rows[world]) for world in WORLDS]


def main() -> None:
    original = json.loads(c.FILE.read_bytes())
    jobs = [(seed,{w:r[w]['share'] for w in WORLDS})
            for seed,r in zip(c.SEEDS,original['people'],strict=True)]
    with ProcessPoolExecutor(max_workers=3,initializer=a.init,initargs=c.objects()) as pool:
        arr = np.array(list(pool.map(worker,jobs)))
    assert arr.shape==(32,2,3,36,9)
    sample = np.random.default_rng(320041).integers(32,size=(10000,32))
    weight = np.array([np.bincount(k,minlength=32)/32 for k in sample])
    output = dict(hashes={p.name:sha256(p.read_bytes()).hexdigest()
                          for p in (PLAN,Path(__file__),TARGET)})
    baseline = json.loads(TARGET.read_bytes())
    for j,world in enumerate(WORLDS):
        output[world] = {}
        for group,ix in BLOCKS.items():
            vals = arr[:,j,:,ix,:]
            assert np.all(vals[:,:,:,0] == vals[:,:1,:,0])
            groups = summarize(vals,weight,('share','public','shuffle'))
            assert groups['share'] == baseline[world][group]['share']
            output[world][group] = {key:groups[key] for key in ('share','public','shuffle')}
        print(world, output[world]['all']['public']['share_minus']['final'])
    if DEST.exists():
        assert json.loads(DEST.read_bytes()) == output
    else:
        with DEST.open('x') as f:
            json.dump(output,f,separators=(',',':'))


if __name__ == '__main__':
    main()
