"""E23 local-only human teaching, optional live Qwen, mandatory local White on new moves."""
from __future__ import annotations

import argparse
import math
import random
import re

from experiments import keel_live
from experiments.inlet_study import ROOT, TEXT, choice, prefix
from experiments.fjord_live import Classroom
from mqr.studies.inlet_agent import LIMIT, SHAPES, Student
from mqr.studies.inlet_loop import Live

HOME = ROOT/'.external/inlet_sessions'


class Lab(Classroom):
    """Expensive, external computations stay outside the rollback state."""
    def __init__(self, device: str, full: bool):
        self.device,self.full,self.qwen = device,full,None

    def model(self) -> Live:
        if self.qwen is None:
            self.qwen = Live(self.device,capacity=4)
        return self.qwen


class Tutor:
    def __init__(self, seed: int):
        self.seed = seed
        self.number = self.turn = self.skips = self.correct = 0
        self.model = Student(threshold=.995)
        self.board = self.last = None
        self.bank = self.model.rows
        self.correctable = False

    def state(self) -> dict:
        s = self.model
        cur = s.key
        q = s.shape(cur) if cur else None
        trial = s.learning.get(cur)
        info = {k:dict(text=t,paid=s.saved[k].n if k in s.saved else s.learning[k].n,
                       status=('已简化' if s.saved[k].compiled is not None else '已通过')
                       if k in s.saved else '预算用完' if s.learning[k].n==LIMIT else '学习中')
                for k,t in s.phrases.items()}
        ended = self.board is not None and self.board.game_over
        return dict(game=self.number+1,turn=self.turn,last=self.last,
                    active=cur,classes=info,correctable=self.correctable,
                    pending=s.pending is not None,total=s.meter['actions'],paid=s.meter['paid'],
                    slots=s.state.width,correct=self.correct,skips=self.skips,approved=len(s.saved),
                    current=[int(v)+1 for v in SHAPES[q]] if cur else [],
                    confidence=trial.confidence if trial else None,
                    margin=self.board.score()['margin_black'] if ended else None)

    def apply(self, event: dict, lookup: Lab | None = None) -> None:
        op = event['op']
        s = self.model
        self.correctable = False
        if op=='play':
            if s.pending is not None or self.turn>=20:
                raise ValueError('请结算判词或开始新局')
            name = event['signal']
            msg = event['text']
            if (not isinstance(msg,list) or len(msg)!=2 or
                not all(isinstance(t,str) and 0<len(t.strip())<=180 for t in msg)):
                raise ValueError('请填写两条指令，每条不超过 180 字')
            text = tuple(t.strip() for t in msg)
            if not self.turn:
                for t in text:
                    if t not in s.rows:
                        if lookup is not None:
                            v = lookup.model().score(t,1)
                            event.setdefault('extra',{})[t] = v
                        else:
                            v = event['extra'][t]
                        if not math.isfinite(v) or abs(v)<1.e-7:
                            raise ValueError('模型对这句话没有可用的区分能力，请改写')
                        s.rows[t] = {'live':[-v,v]}
                s.enter(name,text)
                self.rng = random.Random(self.seed*10**6+self.number)
                self.board = prefix(self.rng)
                for point in self.board.move_history:
                    s.push(point)
            if name!=s.key or text!=s.phrases[name]:
                raise ValueError('同局使用同一名称和两条指令')
            b = self.board
            pair = choice(b,self.rng)
            history = b.move_history[-32:]
            trace = {}
            model = lookup.model() if lookup is not None and lookup.full else None
            i,buy = s.act(pair,scorer=model,trace=trace)
            if i!=s.predict(s.key,s.pending[0]):
                raise ValueError('实时推理与保存的语言分差不一致，未提交本步')
            move = pair[i]
            self.last = dict(before=list(b.board),history=history,pair=list(pair),
                             move=move,trace=trace,mark=None)
            b.play(move)
            if lookup is not None:
                event['reply'] = lookup.reply(b.copy())
                event['action'] = move
            if event['action']!=move or type(event['reply']) is not int or not 0<=event['reply']<100:
                raise ValueError('回放动作不一致')
            b.play(event['reply'])
            self.last['white'] = event['reply']
            s.push(move)
            s.push(event['reply'])
            self.turn += 1
            if self.turn==20:
                b.play(100)
                b.play(100)
            if not buy:
                s.receipt(None)
        elif op in ('mark','skip'):
            if s.pending is None:
                raise ValueError('本次无需判词')
            if op=='mark':
                if type(event.get("correct")) is not bool:
                    raise ValueError("请选择对或错")
                s.receipt(event['correct'])
                self.correct += int(event['correct'])
                self.last['mark'] = event['correct']
                self.correctable = True
            else:
                s.receipt(None)
                self.skips += 1
        elif op=='next':
            if self.turn!=20 or s.pending is not None:
                raise ValueError('请先完成本局及判词')
            self.turn = 0
            self.number += 1
            self.board = self.last = None
        else:
            raise ValueError('未知操作')


class Archive(keel_live.Archive):
    """Uses the original local atomic journal protocol and checks every action on replay."""
    def __init__(self, path, seed: int, lookup):
        super().__init__(path,seed,lookup)
        if not self.records:
            self.tutor = Tutor(seed)
            self.version = self.pack(self.tutor,[])[:32].hex()

    def view(self) -> dict:
        return dict(**super().view(),names=list(self.tutor.model.keys),texts=TEXT,full=self.lookup.full)

    def replay(self, records: list) -> Tutor:
        events = []
        for i,event in enumerate(records):
            if event['op']!='correct':
                events.append(event)
            elif i and records[i-1]['op']=='mark':
                events[-1] = dict(op='mark',correct=not events[-1]['correct'])
            else:
                raise ValueError('只能更正刚才一次判断')
        p = Tutor(self.seed)
        for event in events:
            p.apply(event)
        if records and records[-1]['op']=='correct':
            p.correctable = False
        return p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--name',default='personal')
    parser.add_argument('--port',type=int,default=8823)
    parser.add_argument('--seed',type=int,default=23781)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--full',action='store_true',help='Recompute language outputs for every action')
    args = parser.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]{1,32}',args.name):
        raise ValueError('Invalid ledger name')
    HOME.mkdir(parents=True,exist_ok=True)
    lab = Lab(args.device,args.full)
    keel_live.HTML = ROOT/'experiments/inlet_tutor.html'
    try:
        keel_live.serve(Archive(HOME/(args.name+'.dat'),args.seed,lab),args.port)
    finally:
        lab.close()


if __name__=='__main__':
    main()
