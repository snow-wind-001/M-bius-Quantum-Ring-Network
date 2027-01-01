"""Run the restored native model and use only its emitted address tokens in new Go games."""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import json
import random

import numpy as np
import torch

from experiments.keel_play import questions, language
from experiments.sound_early import native, EXTRA
from experiments.sound_lora import Engine, FORMS, SEEDS, WORDS, PLAY, DATA, ROOT, course
from experiments.sound_play import Exam
from experiments.sound_probe import stage
from mqr.studies.sound_agent import Navigator
from mqr.studies.sound_lora import install

PLAN = ROOT/'analysis/sound_transfer_plan.md'
OUT = DATA/'sound_transfer.json'


def prompts(seed: int) -> tuple:
    rng = random.Random(seed+80111300)
    base,_,_ = course(seed,'cyclic')
    normal,digit,truth = [],[],[]
    for j,(word,t) in enumerate(zip(WORDS,base[0])):
        rows,pair,gold = questions_for(seed)[j]
        def value(a,x):
            return (a//10-x//10)**2+(a%10-x%10)**2
        info = '\n'.join(f'{i+1}: A={value(pair[0],p-1)}, B={value(pair[1],p-1)}'
                         for i,p in enumerate(rows))
        order = rng.randrange(2)
        for sign in [order,1-order]:
            task = ('Go distances by reference number (1 is latest):\n'+info+
                    '\nLook up reference {}. Which point has the '+
                    ('larger' if sign else 'smaller')+' distance? Return only A or B.'+
                    f' If tied, return {"AB"[int(pair[1]<pair[0])^sign]}.')
            normal.append(task.format(word))
            digit.append(task.format(t.lag+1))
            truth.append(gold[t.lag]^sign)
    return normal,digit,truth


questions_for = lru_cache(maxsize=1)(questions)


def actions(scores: torch.Tensor, gold: list, ab: list) -> dict:
    keep = scores[:,ab].argmax(1).tolist()
    raw = scores.argmax(1).tolist()
    return dict(full=sum(a==ab[b] for a,b in zip(raw,gold)),
                choice=sum(a==b for a,b in zip(keep,gold)),valid=sum(a in ab for a in raw),
                paired=sum(keep[i:i+2]==gold[i:i+2] for i in range(0,len(gold),2)))


def next_games(seed: int, teacher: dict, answers: dict, lang: dict) -> dict:
    """No access to the target offsets. One independent set of re-combinations."""
    stages,_,_ = course(seed,'cyclic')
    tasks = [type(t)((stages[0][(j+4)%8].key[0],t.key[1],''),t.lag,
                    stages[0][(j+4)%8].sign) for j,t in enumerate(stages[0])]
    r = random.Random(seed+18672000)
    order = [i for _ in range(16) for i in r.sample(range(8),8)]
    noise = [r.random()<.06 for _ in order]
    signs = {}
    for clock,_,key,code in teacher['commits']:
        if clock<=256:
            signs.setdefault(key[0],code%2)
    exam = Exam(seed+100000)
    prior = sum(sum(s['cost']) for s in teacher['stages'][:2])
    result = {}
    for name,rediscovered in answers.items():
        p = Navigator(lang.__getitem__,learned=rediscovered)
        p.polarity.update(signs)
        run = stage(p,tasks,order,noise,seed+80000,0,exam)
        result[name] = {k:run[k] for k in ['new','outcome','start','end','trajectory','games']}
        result[name].update(total=prior+run['new'],count=len(rediscovered),
                            right=sum(rediscovered.get(t.key[1])==t.lag for t in stages[0]))
    return result


@torch.no_grad()
def main() -> None:
    engine,lang = Engine('cuda'),language()
    refs = json.loads(PLAY.read_text())['cyclic']
    weights = {}
    for arm in ('margin','early'):
        path = ROOT/f'.external/sound_{arm}.npz'
        info = json.loads((DATA/f'sound_{arm}.json').read_text())
        if info['source']!=sha256(PLAY.read_bytes()).hexdigest() or info['archive']!=sha256(path.read_bytes()).hexdigest():
            raise ValueError('Mismatched teacher or adapter')
        with np.load(path,allow_pickle=False) as z:
            if z['seeds'].tolist()!=list(SEEDS):
                raise ValueError('Mismatched deployment order')
            weights[arm] = [torch.tensor(z[k],device=engine.device) for k in ('right','left')]
    ids = [engine.tokenizer.encode(t,add_special_tokens=False) for t in 'AB']
    if any(len(x)!=1 for x in ids):
        raise ValueError('Non-atomic actions')
    ab = [x[0] for x in ids]
    records = {}
    for i,s in enumerate(SEEDS):
        teacher = refs[str(s)]['shared']
        supported = set(teacher['drafts'][1])
        normal,given,truth = prompts(s)
        direct = {'digit':actions(native(engine,given),truth,ab)}
        answers = {'none':{}}
        for arm in ('base','margin','early'):
            mlp = engine.model.model.layers[0 if arm=='early' else -1].mlp
            original = mlp.down_proj
            if arm=='margin':
                install(mlp,weights[arm][0][i],weights[arm][1])
            elif arm=='early':
                install(mlp,weights[arm][0],weights[arm][1][i])
            try:
                direct[arm] = actions(native(engine,normal),truth,ab)
                form = EXTRA[0] if arm=='early' else FORMS[0]
                tokens = native(engine,[form.format(w) for w in WORDS]).argmax(1).tolist()
                answers[arm] = {w:engine.digits.index(v) for w,v in zip(WORDS,tokens)
                                if w in supported and v in engine.digits}
            finally:
                mlp.down_proj = original
        answers['table'] = teacher['drafts'][1]
        keys = list(answers['table'])
        answers['permuted'] = {k:answers['table'][b] for k,b in zip(keys,keys[1:]+keys[:1])}
        games = next_games(s,teacher,answers,lang)
        records[s] = dict(actions=direct,records=games)
        if s%8==0:
            print(s,flush=True)
    out = dict(plan=sha256(PLAN.read_bytes()).hexdigest(),rows=records,source=sha256(PLAY.read_bytes()).hexdigest())
    OUT.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
