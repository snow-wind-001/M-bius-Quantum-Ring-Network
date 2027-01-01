"""Continue E44B students for nine more lessons, checking two controls before feedback."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from experiments import quay44_cycle as parent
from mqr.studies.quay44_fold import Foldable, LIMIT
from mqr.studies.quay44_memory import learner, require

env = parent.env
DIR = env.DATA/'quay44_fold_games'


def sources() -> dict:
    return {**parent.sources(),**env.lock(('analysis/quay44_fold_plan.md',
                 'mqr/studies/quay44_fold.py','experiments/quay44_fold.py'))}


def lessons(seed: int) -> list:
    tasks,_ = parent.curriculum(seed)
    labels = random.Random(f'alias/{seed}').sample(('青','橙','紫'),3)
    step = random.Random(f'quay44/extension/{seed}').choice((-1,1))
    for i,(truth,(axis,_,cue)) in enumerate(parent.ref.tasks(seed+2000,False)):
        j = (truth[axis]+(step if 3<=i<6 else 0))%3
        tasks.append((truth,(axis,labels[j],cue)))
    return tasks


class Matched:
    """A single live action is allowed only if both reference policies agree."""

    def __init__(self):
        self.students = (Foldable(),learner('linked'),learner('linked',True))
        self.primary = self.students[0]
        self.actions = 0
        self.checks = {}
        self.worst = {}
        self.reports = []
        self.outcomes = []

    def compare(self, item: str, arrays: list) -> None:
        err = float(np.max(np.abs(np.stack(arrays)-arrays[0])))
        require(err <= LIMIT,'different '+item)
        self.worst[item] = max(self.worst.get(item,0.),err)
        self.checks[item] = self.checks.get(item,0)+1

    def begin(self, key: str) -> None:
        for student in self.students:
            student.begin(key)
        self.compare('start',[s.post for s in self.students])

    def choose(self, x: np.ndarray, pts: list, review: int | None = None) -> tuple:
        moves = [s.choose(x,pts,review) for s in self.students]
        require(all(v[:3]==moves[0][:3] for v in moves[1:]), 'different decision')
        self.compare('value',[np.asarray(m[3]) for m in moves])
        self.actions += 1
        return moves[0]

    def update(self, delta: np.ndarray, bit: int) -> list:
        changes = [s.update(delta,bit) for s in self.students]
        self.compare('update',[s.post for s in self.students])
        return changes[0]

    def seal(self) -> None:
        n = len(self.primary.aliases)
        record = dict(post=self.primary.post.tolist(),paid=len(self.primary.cards))
        require(2<=record['paid']<=4,'payment limit')
        for s in self.students:
            s.seal()
        self.compare('map',[s.next_map() for s in self.students])
        views = [np.stack([s.recall(j) for j in range(n+1)]) for s in self.students]
        self.compare('read',views)
        originals = np.asarray([prev['post'] for prev in self.reports]+[record['post']])
        self.compare('historical',[originals[:,:3]-originals[:,3:],*views])
        self.outcomes.append(np.stack(views))
        record['bytes'] = [s.memory() for s in self.students]
        record['messages'] = len(self.primary.messages)
        record['folded'] = self.primary.folded_at
        self.reports.append(record)


def rollout(seed: int, base: dict, model=None, engine=None, saved: dict | None = None) -> tuple:
    tasks = lessons(seed)
    cues = env.lang.load()
    matched = Matched()
    rng = random.Random(f'quay44/style/{seed}')
    games = []

    def play(k,review):
        number = len(games)
        if number < 24:
            old = base['games'][number]
            net = None
        else:
            old = saved['games'][number-24] if saved else None
            net = model
        result = parent.ref.ref.play(seed,number,k,tasks[k],rng.randrange(3),review,matched,
                                     cues,net,engine,old,lambda *args:None)
        games.append(result)

    for i,(_,(_,key,_)) in enumerate(tasks):
        matched.begin(key)
        play(i,False)
        matched.seal()
        if i<18:
            row = base['lessons'][i]
            np.testing.assert_allclose(matched.reports[-1]['post'],row['post'],atol=LIMIT,rtol=0.)
            require(matched.reports[-1]['paid']==row['paid'],'replay')
        if i%3==2:
            play((parent.REVIEW+(12,15,0))[i//3],True)
    primary = matched.primary
    require(len(games)==36 and matched.actions==288,'wrong length')
    record = dict(games=games[24:],lessons=matched.reports,actions=matched.actions,
                  checks=matched.checks,worst=matched.worst,attempts=primary.attempts,
                  fold=primary.folded_at,candidate=primary.resident_with_candidate,
                  error=primary.error,peaks=[s.peak for s in matched.students])
    if saved:
        require(all(record[k]==saved[k] for k in record if k!='games'),'different trajectory')
    return record, matched.outcomes


def dependency(seed: int) -> str:
    from hashlib import sha256
    return sha256((parent.DIR/f'{seed}_linked.json').read_bytes()).hexdigest()


def load(seed: int, keys: dict) -> dict:
    obj = json.loads((DIR/f'{seed}.json').read_bytes())
    require(obj['seed']==seed and obj['inputs']==keys and obj['prefix']==dependency(seed),'changed log')
    return obj['record']


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument('--wait',type=int,default=0)
    cli.add_argument('--replay',action='store_true')
    args = cli.parse_args()
    deadline = time.monotonic()+args.wait
    keys = sources()
    old = parent.sources()
    torch.set_num_threads(1)
    DIR.mkdir(exist_ok=True)
    model = parent.ref.ref.Predictor('more')
    for seed in parent.SEEDS:
        prior = parent.DIR/f'{seed}_linked.json'
        while not prior.exists():
            if time.monotonic()>=deadline:
                raise FileNotFoundError(prior)
            time.sleep(4)
        path = DIR/f'{seed}.json'
        if path.exists() and not args.replay:
            load(seed,keys)
            continue
        logged = parent.load(seed,'linked',old)['record']
        saved = load(seed,keys) if args.replay else None
        dep = dependency(seed)
        with (nullcontext() if saved else env.SayuriGTPClient(
                *env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)) as teacher:
            record,_ = rollout(seed,logged,model,teacher,saved)
        if not saved:
            require(sources()==keys and dep==dependency(seed),'source changed')
            with path.with_suffix('.partial').open('x') as f:
                json.dump(dict(seed=seed,prefix=dep,inputs=keys,record=record),f,
                          allow_nan=False,separators=(',',':'))
            path.with_suffix('.partial').rename(path)
        print(seed,record['fold'],flush=True)


if __name__=='__main__':
    main()
