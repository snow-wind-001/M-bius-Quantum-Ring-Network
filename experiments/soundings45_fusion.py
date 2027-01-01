"""E45 exploratory live experiment. A paid move can revise both query axes."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random

import numpy as np
import torch

from experiments import quay44_run as ref
from mqr.studies.soundings45_fusion import ARMS, Fusion, require
from mqr.studies.strait41_alias import OPS

env = ref.ref.env
SEEDS = tuple(range(45201,45219))
DIR = env.DATA/'soundings45_fusion_games'


def sources() -> dict:
    return {**ref.sources(),**env.lock(('analysis/soundings45_fusion_plan.md',
                        'mqr/studies/soundings45_fusion.py','experiments/soundings45_fusion.py'))}


def scores() -> dict:
    """Use fixed Qwen3-0.6B unnormalized logits, including all three choices."""
    env.lang.load()
    return json.loads(env.lang.FILE.read_bytes())['scores']


def tasks(seed: int) -> list:
    """Examiner-only choice of one of the two smallest top-two gaps per scope."""
    raw = scores()
    def gap(text):
        a,b,_ = sorted(raw[text],reverse=True)
        return a-b
    words = [sorted(group,key=gap)[seed%2] for group in env.lang.SPACE]
    keys = random.Random(f'alias/{seed}').sample(('青','橙','紫'),3)
    return [(truth,(0,keys[truth[0]],words[truth[1]])) for truth,_ in ref.tasks(seed,False)]


class Grid(ref.ref.Predictor):
    """Expose all nine public utilities, before receiving a reply."""

    def menu(self, history: list, axis: int, explicit: int, pts: list) -> np.ndarray:
        require(axis==0 and explicit==-1, 'no explicit label allowed')
        frames = self.field(history)
        frames[1:] = frames[:1]-frames[1:]
        return (OPS[:,pts]@frames.T).transpose(1,2,0).reshape(16,9)


def rollout(seed: int, mode: str, model=None, engine=None, saved: dict | None = None,
            direct: bool = False, observe=None) -> dict:
    student = Fusion(mode,direct)
    raw = scores()
    lessons = tasks(seed)
    mask = {word:-1 for word in raw}
    rng = random.Random(f'fusion45/style/{seed}')
    games,rows = [],[]

    def watch(phase,*args):
        if observe:
            observe(i,phase,student)

    def play(index,review):
        n = len(games)
        old = saved['games'][n] if saved else None
        games.append(ref.ref.play(seed,n,index,lessons[index],rng.randrange(3),review,
                                   student,mask,model,engine,old,watch))

    for i,(_,(_,key,word)) in enumerate(lessons):
        student.begin(key,word,np.asarray(raw[word]))
        watch('begin')
        start = student.post.tolist()
        play(i,False)
        require(student.count == 8 and 1<=len(student.cards)<=4,'invalid teaching budget')
        row = dict(start=start, post=student.post.tolist(),paid=len(student.cards))
        student.seal()
        row.update(weights=student.recall(i).tolist(),margin=float(student.read(i)[-1]))
        watch('end')
        rows.append(row)
        if saved:
            for k,v in row.items():
                np.testing.assert_allclose(v,saved['lessons'][i][k],rtol=0.,atol=1.e-9)
        if i%3 == 2:
            play(i//3,True)
    require(len(games)==12 and len(student.blocks)==2,'missing lesson')
    return dict(games=games,lessons=rows,checks=student.checks,worst=student.worst,
                peak=student.peak,end=student.memory())


def load(seed: int, mode: str, keys: dict) -> dict:
    record = json.loads((DIR/f'{seed}_{mode}.json').read_bytes())
    require(record['seed']==seed and record['mode']==mode and record['inputs']==keys,'inputs changed')
    return record['record']


def one(job: tuple) -> tuple:
    seed,mode,keys,replay = job
    dst = DIR/f'{seed}_{mode}.json'
    old = load(seed,mode,keys) if replay else None
    model = Grid('more')
    with (nullcontext() if old else env.SayuriGTPClient(
            *env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)) as teacher:
        record = rollout(seed,mode,model,teacher,old)
    control = rollout(seed,mode,saved=record,direct=True)
    for field in ('peak','end','checks'):
        require(control[field] == record[field], 'control budget')
    if not old:
        require(sources() == keys,'input changed')
        with dst.with_suffix('.partial').open('x') as out:
            json.dump(dict(seed=seed,mode=mode,inputs=keys,record=record),out,
                      separators=(',',':'),allow_nan=False)
        dst.with_suffix('.partial').rename(dst)
    return seed,mode


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument('--jobs',type=int,choices=range(1,7),default=4)
    cli.add_argument('--replay',action='store_true')
    args = cli.parse_args()
    torch.set_num_threads(1)
    keys = sources()
    require(json.loads((env.DATA/'crossing42_fit_more.json').read_bytes())['inputs']
            ==ref.ref.scale.inputs('more'),'training fingerprint')
    DIR.mkdir(exist_ok=True)
    jobs = []
    for seed in SEEDS:
        for mode in ARMS:
            if not args.replay and (DIR/f'{seed}_{mode}.json').exists():
                load(seed,mode,keys)
            else:
                jobs.append((seed,mode,keys,args.replay))
    with ProcessPoolExecutor(args.jobs) as pool:
        for answer in pool.map(one,jobs):
            print(*answer,flush=True)


if __name__=='__main__':
    main()
