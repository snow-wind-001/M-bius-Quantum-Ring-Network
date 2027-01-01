"""Online vocabulary correction using only commitments on confident stored skills."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import random

import numpy as np

from analysis.sail_summary import paired
from experiments.shore_study import Check, TEXT, DATA, ROOT, school, digest, menu, GoBoard, closest
from experiments.shore_text import PAIRS
from mqr.studies.shore_dialogue import Dialogue

SEEDS = range(19401,19433)
MODES = ('correct','off','zero','given','early')
PLAN = ROOT/'analysis/shore_words_plan.md'
OUT = DATA/'shore_words.json'


def question(p: Dialogue, check: Check, text: str, sign: int) -> float:
    if p.calibration=='given':
        return 1.-2.*sign
    return check.margin[text]


def exam(p: Dialogue, check: Check, names: list, maps: list) -> list:
    response = (np.stack([p.read(w) for w in names])@check.bits.T).round(10)
    y = check.bits.T[np.stack(maps)]
    return [float(((response<.5 if p.belief(text,question(p,check,text,i))<0 else response>.5)
                   ==(y^i)).mean()) for pair in PAIRS for i,text in enumerate(pair)]


def stage(p: Dialogue, check: Check, words: list, maps: list, seed: int, block: int,
          *, early: bool) -> dict:
    r = random.Random(seed*69017+block)
    phrase = [j for _ in range(11) for j in r.sample(range(12),12)]
    order = [j for _ in range(16) for j in r.sample(range(8),8)]
    start = p.paid
    lang = sum(p.votes.values())
    hits,records,trajectory = 0,[],bytearray()
    for t,index in enumerate(order):
        key = 200000*seed+block*8192+16*t
        if t%32==0:
            board = GoBoard(10)
            p.clear_board()
            opening = random.Random(key)
            for _ in range(8):
                a = menu(board,opening,1)[0]
                board.play(a)
                p.observe(a)
        who = block if block<4 else r.randrange(2) if block==4 else block-1
        pair = tuple(menu(board,random.Random(key+1),2))
        j = phrase[t] if early or block>=4 else phrase[t]%2
        sign = j%2
        text = PAIRS[j//2][sign]
        name = words[who]
        margin = question(p,check,text,sign)
        decision = p.decide(name,check.keys[name],index,text,margin,pair)
        true = closest(board.move_history,pair,int(maps[who][index]))^sign
        black = pair[decision.choice]
        board.play(black)
        white = menu(board,random.Random(key+2),1)[0]
        board.play(white)
        p.observe(black)
        p.observe(white)
        noisy = r.random()<.06
        ok = decision.choice==true
        p.settle(bool(ok^noisy) if decision.buy else None)
        trajectory.extend([index,j,*pair,black,white,int(decision.buy),int(ok),int(noisy)])
        hits += int(ok)
        if (t+1)%32==0:
            board.play(100)
            board.play(100)
            if len(board.move_history)!=74 or not board.game_over:
                raise ArithmeticError('Incomplete game')
            records.append(board.score()['margin_black'])
    return dict(hits=hits,paid=p.paid-start,semantic=sum(p.votes.values())-lang,
                games=records,trajectory=sha256(trajectory).hexdigest())


def run(seed: int) -> tuple:
    check = Check(seed,json.loads(TEXT.read_text()))
    words,maps,_ = school(seed,'compose')
    out = {}
    for name in MODES:
        p = Dialogue('correct' if name=='early' else name)
        blocks,scores = [],[]
        for i in range(9):
            blocks.append(stage(p,check,words,maps,seed,i,early=name=='early'))
            if i>=3:
                scores.append(exam(p,check,words[2:4],maps[2:4]))
        total = sum(a['paid'] for a in blocks)
        if p.paid!=total or p.moves!=1152 or p.paid!=sum(p.votes.values())+sum(x.receipts.sum() for x in p.book.values()):
            raise ArithmeticError('Bad receipts')
        out[name] = dict(total=total,prior=sum(v['paid'] for v in blocks[:4]),calibrate=blocks[4]['paid'],
                         new=sum(v['paid'] for v in blocks[-4:]),texts=sum(p.votes.values()),
                         online=sum(v['hits'] for v in blocks[-4:])/512,
                         before=np.mean(scores[0]),after=np.mean(scores[1]),old=np.mean(scores[-1]),
                         end=np.mean(exam(p,check,words[4:],maps[4:])),
                         signs=sum((p.belief(t,question(p,check,t,j))<0)==bool(j)
                                   for pair in PAIRS for j,t in enumerate(pair)),
                         blocks=blocks,panel=scores,odds=p.odds)
    return seed,out


def main() -> None:
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = dict(pool.map(run,SEEDS))
    values = {a:{k:np.array([v[a][k] for v in rows.values()]) for k in
                 ('total','prior','calibrate','new','texts','online','before','after','old','end','signs')}
              for a in MODES}
    mean = {m:{k:a.mean() for k,a in stats.items()} for m,stats in values.items()}
    delta = {m:{k:paired(values['correct'][k]-a) for k,a in stats.items()}
             for m,stats in values.items() if m!='correct'}
    out = dict(plan=digest(PLAN),text=digest(TEXT),rows=rows,means=mean,correct_minus=delta)
    OUT.write_text(json.dumps(out,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
