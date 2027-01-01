"""Local E21 teaching room. A private rule and its grades stay in the browser."""
from __future__ import annotations

import argparse
from hashlib import sha256
import re

import numpy as np

from experiments import delta_live, keel_live
from experiments.keel_play import menu
from experiments.shore_live import Source, ROOT
from mqr.studies.estuary_agent import Diagnostic, Lesson, Request, GAIN, masks

HOME = ROOT/'.external/estuary_sessions'


class Tutor(delta_live.Tutor):
    """One fully replayable teaching session. Slot state never contains the user's true lag."""
    def __init__(self, seed: int):
        keel_live.Tutor.__init__(self,seed)
        self.model = Diagnostic()
        self.quiz = self.variant = None
        self.adjustable = False
        self.extra = {}
        self.adjustments = self.variants = 0
        self.opening()

    def _alias(self, text: str) -> float:
        base = np.clip(self.bank[text],-2.,2.)+self.model.words.get(text,0.)
        return float(base+self.extra.get(text,0.))

    def predict(self, text: str) -> np.ndarray:
        if text==self.model.current.text:
            return self.model.response()
        return np.tanh(.5*self._alias(text))*self.model.current.state.address

    def ordinary(self, name: str, text: str) -> dict:
        a = self.model
        points = menu(self.board,self.rng(10+2*self.round),2)
        order = self.rng(100+self.round//16*2+self.round%2).sample(range(8),8)
        i = order[(self.round%16)//2]
        _,votes = masks(a.delay.rows,points)
        support = 2.*votes[0]-1.
        c = int(round(.5+.5*float(self.predict(text)[i]@support),10)>.5)
        # Keep the same previously purchased preferences, remove only the old maps.
        t = a.current
        shadow = Lesson(t.text,t.raw,[],{},.5).infer(t.counts,t.paid)
        alt = shadow.signed if t.text==text else np.tanh(.5*self._alias(text))*shadow.address
        other = int(round(.5+.5*float(alt[i]@support),10)>.5)
        a.steps += 1
        return dict(self.act(i,points,c),shadow=points[other],name=name,text=text)

    def begin(self, event: dict, lookup) -> None:
        a = self.model
        if a.pending or self.variant or self.board.game_over:
            raise ValueError('请先结算或开新局')
        name,text = event['signal'],event['text']
        if not isinstance(name,str) or not isinstance(text,str):
            raise ValueError('请提供代号和指令')
        name,text = name.strip(),text.strip()
        if not 1<=len(name)<=30 or not 1<=len(text)<=300:
            raise ValueError('代号或指令长度有误')
        if text not in self.bank:
            value = event['margin'] if lookup is None else lookup.value('margins',text)
            if not np.isfinite(value):
                raise ValueError('无效语句')
            self.bank[text] = event['margin'] = float(value)
        task = a.bank.stats.get(name) or a.drafts.get(name,(None,None))[1]
        first = task.text if task is not None else text
        key = None
        if task is None:
            key = event['key'] if lookup is None else lookup.value('keys',name)
            event['key'] = np.asarray(key).tolist()
        a.activate(name,key,first,self.bank[first])
        self.quiz = None
        row = self.rng(self.round+240).randrange(8)
        q = None
        if text!=first:
            if not a.done:
                raise ValueError('请先用这个代号原来的问法完成初课，再练改写。原句为 '+first)
            if abs(self._alias(text))<5.6:
                points = menu(self.board,self.rng(10+2*self.round),12)
                pairs,votes = masks(a.delay.rows,points)
                options = np.flatnonzero(abs(votes.sum(1)-4)==4)
                if len(options):
                    j = int(options[0])
                    pair = tuple(map(int,pairs[j]))
                    near = int(votes[j,0])
                    q = Request(row,pair,near^int(self._alias(text)<0),True,'phrase')
                    self.variant = text,near,q.choice
        elif not a.done:
            points = menu(self.board,self.rng(10+2*self.round),12)
            q = a.ask(row,points,teach=True)
        if q is None:
            action = self.ordinary(name,text)
            self.previous = dict(action,reason='automatic',verdict=None)
            self.latest = 'automatic'
        else:
            self.previous = dict(self.act(q.index,q.pair,q.choice),name=name,text=text,
                                 reason=q.reason,verdict=None)
            self.latest = 'await'

    def apply(self, command: dict, lookup=None) -> dict:
        op = command['op']
        a = self.model
        if op=='play':
            self.begin(command,lookup)
        elif op in ('mark','skip'):
            skip = op=='skip'
            value = None if skip else command['correct']
            if not skip and type(value) is not bool:
                raise ValueError('需要一个明确的正误判断')
            if self.variant:
                text,near,choice = self.variant
                if not skip:
                    y = choice^int(not value)
                    self.extra[text] = self.extra.get(text,0.)+(GAIN if y==near else -GAIN)
                    self.variants += 1
                a.steps += 1
                self.variant = None
                self.latest = 'meaning'
            else:
                a.settle(value,skip=skip)
                self.latest = 'update'
            if skip:
                self.passes += 1
                self.latest = 'skipped'
            else:
                self.verdicts += int(value)
                self.previous['verdict'] = value
        elif op=='next':
            if not self.board.game_over or self.variant or a.pending:
                raise ValueError('请先走完本局')
            self.number += 1
            self.quiz = None
            self.opening()
            self.latest = 'new'
        else:
            raise ValueError('操作无效')
        if op!='next' and not self.variant and not a.pending:
            self.quiz = self.ordinary(self.previous['name'],self.previous['text'])
        self.adjustable = op=='mark'
        return self.state()

    def state(self) -> dict:
        a = self.model
        info = {}
        if a.active:
            t = a.current
            z = t.state
            i = int(np.argmax(z.paths)) if len(z.paths) else None
            text = self.previous['text'] if self.previous else t.text
            p = z.positive if text==t.text else float(.5+.5*np.tanh(.5*self._alias(text)))
            info = dict(path=[] if i is None else list(t.source[i]),weight=float(z.paths.sum()),
                        estimated=[int(j)+1 if v>=.8 else None
                                   for j,v in zip(z.address.argmax(1),z.address.max(1))],
                        bills=t.paid,risk=z.risk,prob=p,far=p<.5,done=a.done,
                        committed=a.committed,initial=t.text,ratio=float(np.exp(min(10.,t.log_ratio))))
        pending = bool(a.pending or self.variant)
        return dict(game=self.number+1,turn=self.round,stones=self.board.board,history=self.board.move_history,
                    pending=pending,total=a.steps+int(pending),paid=a.paid+self.variants,
                    last=self.previous,quiz=self.quiz,active=a.active,names=list(a.bank.stats),
                    sentences={w:t.text for w,t in a.bank.stats.items()},
                    blocks=len(a.bank.blocks),wakes=a.bank.wakes,trial=len(a.drafts),released=a.rejected,
                    meanings=self.variants,correct=self.verdicts,skips=self.passes,learned=info,
                    latest=self.latest,adjustable=self.adjustable,corrections=self.adjustments,
                    score=self.board.score()['margin_black'] if self.board.game_over else None)


class Archive(delta_live.Archive):
    def replay(self, records: list) -> Tutor:
        events = []
        corrections = 0
        for index,event in enumerate(records):
            if event['op']=='correct':
                if index==0 or records[index-1]['op']!='mark':
                    raise ValueError('没有待更正的判词')
                events[-1] = dict(op='mark',correct=not events[-1]['correct'])
                corrections += 1
            else:
                events.append(event)
        pupil = Tutor(self.seed)
        for event in events:
            pupil.apply(event)
        pupil.adjustments = corrections
        if records and records[-1]['op']=='correct':
            pupil.adjustable = False
        return pupil

    def pack(self, tutor: Tutor, records: list) -> bytes:
        body = keel_live.canonical(dict(version=21,seed=self.seed,records=records,last=tutor.state()))
        return sha256(body).digest()+body


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--name',default='personal')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--port',type=int,default=8821)
    args = parser.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]{1,48}',args.name) or not 1024<=args.port<=65535:
        raise ValueError('Invalid name or port')
    HOME.mkdir(parents=True,exist_ok=True,mode=0o700)
    archive = Archive(HOME/(args.name+'.e21'),21083,Source(args.device))
    original = keel_live.HTML
    try:
        keel_live.HTML = ROOT/'experiments/estuary_tutor.html'
        keel_live.serve(archive,args.port)
    except KeyboardInterrupt:
        print('已保存在本机。')
    finally:
        keel_live.HTML = original


if __name__=='__main__':
    main()
