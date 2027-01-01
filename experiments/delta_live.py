"""E20. One teacher response can change the student, paired checks never can."""
from __future__ import annotations

import argparse
from hashlib import sha256
import re

import numpy as np

from experiments import keel_live, sail_live
from experiments.keel_play import menu
from experiments.shore_live import Source, ROOT
from mqr.studies.delta_agent import new_task
from mqr.studies.delta_focus import finished
from mqr.studies.delta_teach import Curious
from mqr.studies.shore_dialogue import Dialogue

HOME = ROOT/'.external/delta_sessions'


class Player(Dialogue, Curious):
    """Register the original sentence and update its polarity or one task, exclusively."""
    def exercise(self, name: str, key: np.ndarray, i: int, text: str, points: list[int]) -> tuple:
        margin = self.semantic(text)
        far = self.belief(text,margin)<0
        row,pair,_ = self.select(name,key,i,far,points,'active')
        answer = self.decide(name,key,row,text,margin,pair)
        w,index,opt,c,_ = self.pending
        self.pending = w,index,opt,c,True
        return row,pair,answer.choice,'meaning' if self.review else 'skill'

    def check(self, name: str, key: np.ndarray, i: int, text: str, points: list[int]) -> tuple:
        """The shadow only sees the same purchased skill counts and the same sentence direction."""
        far = self.belief(text,self.semantic(text))<0
        q = self.ask(name,key,i,far,points,'random',feedback=False)
        without = new_task([],0,'novel')
        without.wins = self.book[name].wins
        p = float(without.posterior()[0][i]@self.pending[2])
        self.settle(None)
        return q.pair,q.offer.choice,int(round(p,10)>.5)


class Tutor(keel_live.Tutor):
    def __init__(self, seed: int):
        super().__init__(seed)
        self.model = Player()
        self.model.semantic = self.bank.__getitem__
        self.adjustable = False
        self.quiz = None
        self.opening()

    def act(self, row: int, pair: tuple[int,int], choice: int) -> dict:
        before = self.board.move_history[-8:]
        stones = list(self.board.board)
        move = pair[choice]
        self.board.play(move)
        white = menu(self.board,self.rng(11+2*self.round),1)[0]
        self.board.play(white)
        self.model.observe(move)
        self.model.observe(white)
        self.round += 1
        if self.round==32:
            self.board.play(100)
            self.board.play(100)
        return dict(index=row+1,pair=pair,move=move,white=white,history=before,stones=stones)

    def ordinary(self, name: str, text: str) -> dict:
        a = self.model
        points = menu(self.board,self.rng(10+2*self.round),2)
        order = self.rng(100+self.round//16*2+self.round%2).sample(range(8),8)
        i = order[(self.round%16)//2]
        pair,choice,shadow = a.check(name,a.names[name],i,text,points)
        return dict(self.act(i,pair,choice),shadow=pair[shadow],name=name,text=text)

    def apply(self, command: dict, lookup=None) -> dict:
        op = command['op']
        a = self.model
        if op=='play':
            if a.pending is not None or self.board.game_over:
                raise ValueError('请先结算或开新局')
            name,text = command['signal'],command['text']
            if not isinstance(name,str) or not isinstance(text,str):
                raise ValueError('请提供代号和指令')
            name,text = name.strip(),text.strip()
            if not 1<=len(name)<=30 or not 1<=len(text)<=300:
                raise ValueError('代号或指令长度有误')
            if text not in self.bank:
                margin = command['margin'] if lookup is None else lookup.value('margins',text)
                if not np.isfinite(margin):
                    raise ValueError('无效语句表示')
                self.bank[text] = command['margin'] = float(margin)
            if name not in a.names:
                raw = command['key'] if lookup is None else lookup.value('keys',name)
                key = np.asarray(raw,dtype=float)
                command['key'] = key.tolist()
            else:
                key = a.names[name]
            a.activate(name,key)
            self.quiz = None
            if finished(a.read(name)) and abs(a.belief(text,self.bank[text]))>=5.6:
                action = self.ordinary(name,text)
                self.previous = dict(action,reason='automatic',verdict=None)
                self.latest = 'automatic'
            else:
                points = menu(self.board,self.rng(10+2*self.round),12)
                seed = self.rng(self.round+240).randrange(8)
                row,pair,c,reason = a.exercise(name,key,seed,text,points)
                self.previous = dict(self.act(row,pair,c),name=name,text=text,reason=reason,verdict=None)
                self.latest = 'await'
        elif op in ('mark','skip'):
            if a.pending is None:
                raise ValueError('没有待核实的问题')
            if op=='skip':
                a.decline()
                self.passes += 1
                self.latest = 'skipped'
            else:
                v = command['correct']
                self.latest = a.settle(v)
                self.previous['verdict'] = v
                self.verdicts += int(v)
        elif op=='next':
            if not self.board.game_over or a.pending is not None:
                raise ValueError('请先走完本局')
            self.number += 1
            self.quiz = None
            self.opening()
            self.latest = 'new'
        else:
            raise ValueError('操作无效')
        if op!='next' and a.pending is None:
            self.quiz = self.ordinary(self.previous['name'],self.previous['text'])
        self.adjustable = op=='mark'
        return self.state()

    def state(self) -> dict:
        a = self.model
        info = {}
        if a.active:
            t = a.book[a.active]
            _,w,ratio,_ = t.estimate()
            best = int(w.argmax())
            z = a.read(a.active)
            info = dict(ratio=ratio,peak=a.max_ratio.get(a.active,0.),active=ratio>=20,
                        path=[] if best==len(t.maps) else list(t.source[best]),weight=float(w[best]),
                        estimated=[int(j)+1 if c>=.8 else None for j,c in zip(z.argmax(1),z.max(1))],
                        bills=int(t.receipts.sum()),risk=float(1-z.max(1).mean()))
            if self.previous:
                phrase = self.previous['text']
                info.update(far=a.belief(phrase,self.bank[phrase])<0,votes=a.votes.get(phrase,0))
        return dict(game=self.number+1,turn=self.round,stones=self.board.board,history=self.board.move_history,
                    pending=a.pending is not None,total=a.moves+int(a.pending is not None),paid=a.paid,
                    last=self.previous,quiz=self.quiz,active=a.active,names=list(a.names),
                    meanings=sum(a.votes.values()),correct=self.verdicts,skips=self.passes,learned=info,
                    latest=self.latest,adjustable=self.adjustable,
                    score=self.board.score()['margin_black'] if self.board.game_over else None)


class Archive(sail_live.Archive):
    def replay(self, records: list) -> Tutor:
        events = []
        for event in records:
            if event['op']=='correct':
                if not events or events[-1]['op']!='mark':
                    raise ValueError('没有待更正的判词')
                events[-1] = dict(op='mark',correct=not events[-1]['correct'])
            else:
                events.append(event)
        pupil = Tutor(self.seed)
        for event in events:
            pupil.apply(event)
        return pupil

    def pack(self, tutor: Tutor, records: list) -> bytes:
        body = keel_live.canonical(dict(version=20,seed=self.seed,records=records,last=tutor.state()))
        return sha256(body).digest()+body

    def handle(self, payload: dict) -> dict:
        if not isinstance(payload,dict) or not isinstance(payload.get('op'),str):
            raise ValueError('请求格式有误')
        fields = {'play':{'text','signal'},'mark':{'correct'},'correct':set(),'skip':set(),'next':set()}
        if payload['op'] not in fields or set(payload)!=(fields[payload['op']]|{'version','op'}):
            raise ValueError('包含多余或缺失的字段')
        try:
            return super().handle(payload)
        except ArithmeticError as exc:
            raise ValueError('更新未通过数值检查，未改变存档') from exc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--name',default='personal')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--port',type=int,default=8820)
    args = parser.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]{1,48}',args.name) or not 1024<=args.port<=65535:
        raise ValueError('Invalid name or port')
    HOME.mkdir(parents=True,exist_ok=True,mode=0o700)
    service = Archive(HOME/(args.name+'.e20'),20083,Source(args.device))
    original = keel_live.HTML
    try:
        keel_live.HTML = ROOT/'experiments/delta_tutor.html'
        keel_live.serve(service,args.port)
    except KeyboardInterrupt:
        print('已保存在本机。')
    finally:
        keel_live.HTML = original


if __name__=='__main__':
    main()
