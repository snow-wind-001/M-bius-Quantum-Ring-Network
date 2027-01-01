"""Paid exceptions, held-out order intervention and compiled table equivalence."""
from hashlib import sha256
import json
import random

import numpy as np

from analysis.dune_check import evaluate
from analysis.dune_island_check import verify
from analysis.sail_summary import paired
from experiments.dune_exception import ARMS, SEEDS, FILE, inputs, run, base
from mqr.go import GoBoard
from mqr.studies.dune_agent import DEPTHS, State, candidates, FULL


def flip(code: int, rng: random.Random) -> tuple:
    """Two legal prefixes, identical board and menu mask, opposite labels."""
    i = 32-DEPTHS[code//8]
    for _ in range(256):
        b = base.prefix(rng)
        x = b.move_history
        if len(set(x))!=32 or b.board.count(0)!=68:
            continue
        j = rng.choice([k for k in range(i%2,32,2) if k!=i and 32-k not in DEPTHS])
        y = x.copy()
        y[i], y[j] = y[j], y[i]
        c = GoBoard(10)
        try:
            for p in y:
                c.play(p)
        except ValueError:
            continue
        if b.position_key()!=c.position_key() or b.legal_moves()!=c.legal_moves():
            continue
        for _ in range(60):
            pair = tuple(base.menu(b,rng,2))
            if base.judge(x,pair,code) != base.judge(y,pair,code):
                return x,y,pair
    raise RuntimeError('No counterfactual')


def interventions() -> tuple:
    out = np.zeros((32,32))
    rng = random.Random(28100000)
    controls = []
    for code in range(32):
        for _ in range(32):
            x,y,pair = flip(code,rng)
            controls.append((x,y,pair))
            hits = np.ones(32)
            for moves in (x,y):
                state = State(32)
                for p in moves:
                    state.observe(p)
                votes = candidates(state,pair,FULL)
                target = base.judge(moves,pair,code)
                for k in range(32):
                    a = votes>>k & 1
                    assert base.judge(moves,pair,k)==a
                    hits[k] *= a==target
            out[code] += hits/32
    assert np.all(np.diag(out)==1)
    return out,controls


def main() -> None:
    raw, games, counts = verify(FILE, SEEDS, ARMS, run, base.paper(2810000),inputs())
    for s,row in raw['rows'].items():
        assert row['forest']['digest']==row['queue']['digest']==row['table']['digest']
        for a in ARMS:
            x = row[a]
            for e in x['ledger']:
                assert e['code']==row['forest']['ledger'][e['i']]['code']
    val = evaluate(raw,ARMS,'forest')
    for arm, item in val['diff'].items():
        d = item['delta']
        item['exception_pass'] = bool(item['criteria'] and d['exception_end'][1]>=-.02
                                      and (arm=='late' or d['old_f'][2]<=.03))
    grid,examples = interventions()
    by_arm = {}
    for arm in ARMS:
        values = []
        for row in raw['rows'].values():
            fresh = [x for x in row[arm]['ledger'] if x['i']>=10 and x['i']%10<8]
            val0 = np.mean([grid[x['code'],x['trace'][0]] for x in fresh])
            val1 = np.mean([grid[x['code'],x['after']] for x in fresh])
            val2 = np.mean([grid[x['code'],x['after']] for x in fresh if x['exception']])
            val3 = np.mean([grid[x['code'],x['after']] for x in fresh if x['code']//8>=2])
            count = row[arm]['count']
            values.append([val0,val1,val2,val3,count.get('direct',0),count.get('conflict',0)])
        by_arm[arm] = {k:paired(q) for k,q in zip(('start','end','exception','long','direct','conflict'),
                                                 np.array(values).T)}
    val.update(games=games,digest=sha256(FILE.read_bytes()).hexdigest(),counts=counts,streams=len(SEEDS),
               passing=int((np.array(raw['scores'])>=.8).sum()), intervention=by_arm, panel=grid.tolist())
    (base.OUT/'dune_flips.json').write_text(json.dumps(examples,separators=(',',':'))+'\n')
    (base.OUT/'dune_exception_check.json').write_text(json.dumps(val,allow_nan=False,indent=2)+'\n')
    print('verified',games,val['passing'],len(examples))


if __name__ == '__main__':
    main()
