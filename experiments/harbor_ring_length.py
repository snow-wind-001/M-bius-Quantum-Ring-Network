"""Post hoc nested held-out multi-game streams without extra feedback."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analysis.harbor_ring_score import load
from experiments.harbor_ring import (
    ARMS, FILE, History, ROOT, SEEDS, TABLE, WORLDS, games, inputs, offsets, stream, teacher,
)
from experiments.tidal_orth_games import play
from mqr.studies.harbor_ring import TURN, successes

SEED = 3451009
GROUPS = 384
TARGET = FILE.with_name('harbor_ring_length.json')
PLAN = ROOT/'analysis/harbor_ring_length_plan.md'


def main() -> None:
    data = load()
    log = inputs()
    rows = games(np.random.default_rng(SEED),32*GROUPS)
    seen = set()
    for s in SEEDS:
        seen.update(map(bytes,stream(s)[0]))
    seen.update(map(bytes,games(np.random.default_rng(3450001),1024)))
    for p in rows:
        assert bytes(p) not in seen
        seen.add(bytes(p))
        assert repr(play(p,log['legal']))==log['board']
    print('verified',len(rows),flush=True)
    truth = teacher(rows).reshape(GROUPS,32,7)
    entries = rows.reshape(GROUPS,32,96)
    state = np.zeros((GROUPS,7,2),np.float16)
    state[:,:,0] = 1
    packed = np.zeros(GROUPS,np.uint32)
    ids = np.arange(GROUPS)
    table = np.asarray(TABLE)
    sine = np.array(TURN)
    output = dict(source={k.name:sha256(k.read_bytes()).hexdigest() for k in
                        (PLAN,Path(__file__),FILE)},seed=SEED,prefixes=len(rows),groups=GROUPS,
                  digest=sha256(rows.tobytes()).hexdigest())
    for game in range(32):
        for t in range(72):
            k,i = table[entries[:,game,t]].T
            shift = np.uint32(5)*k.astype(np.uint32)
            v = (packed>>shift)&31
            if t%2:
                state[ids,k,1] *= -1
                new = (17-v)%17
            else:
                x,y = state[ids,k].astype(float).T
                c,s = sine[i].T
                state[ids,k,0] = c*x-s*y
                state[ids,k,1] = c*y+s*x
                new = (v+np.array([0,1,2,3,6,10],dtype=np.uint32)[i])%17
            packed ^= (new^v)<<shift
        if game+1 not in (1,8,32):
            continue
        expected = truth[:,:game+1].sum(1)%17
        bits = np.column_stack([(packed>>(5*k))&31 for k in range(6)]+[np.zeros(GROUPS,int)])
        np.testing.assert_array_equal(bits,expected)
        xx,yy = state.astype(float).transpose(2,0,1)
        z = xx+1j*yy
        predicted = np.round(np.angle(z)*17/(2*np.pi)).astype(int)%17
        err = abs(np.exp(2j*np.pi*expected/17)-z)
        if game==0:
            h = History(ARMS['full'])
            for i,game_row in enumerate(entries[:,0].tolist()):
                h.read(game_row,TABLE)
                np.testing.assert_array_equal(np.stack(list(h.slots.values())),state[i,:6])
        result = dict(max_error=float(err.max()),wrong=int((predicted!=expected).sum()),
                      max_norm_error=float(abs(1.-abs(z)).max()))
        for wi,world in enumerate(WORLDS):
            results = []
            for ix,s in enumerate(SEEDS):
                _,cues,psi,_,tasks = stream(s)
                target = offsets(tasks,psi,world)
                correct = []
                for (a,b),goal in zip(tasks,target,strict=True):
                    final = np.flatnonzero((cues[:,:2]==[a,b]).all(1))[-1]
                    mask = int(data['records'][ix,wi,0,final,0])
                    lookup = np.asarray(successes(mask))
                    delta = (expected[:,a]-expected[:,b]+goal)%17
                    correct.append([lookup[(delta-model[:,a]+model[:,b])%17].mean()/17
                                    for model in (predicted,bits,truth[:,game])])
                results.append(np.mean(correct,axis=0))
            result[world] = np.mean(results,axis=0).tolist()
        output[str(game+1)] = result
        print(game+1,result)
    if TARGET.exists():
        assert output==json.loads(TARGET.read_text())
    else:
        with TARGET.open('x') as f:
            json.dump(output,f,indent=2)


if __name__=='__main__':
    main()
