"""A durable private classroom. Public prompts are visible, frame labels are not."""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import random
import re
from types import SimpleNamespace

import numpy as np

from experiments import keel_live
from experiments.buoyant_live import Source
from experiments.dune_study import DEPTHS, FIELDS, NAMES, ROOT, menu, prefix, rotated
from mqr.studies.buoyant_agent import Cue
from mqr.studies.dune_agent import single, T, H
from mqr.studies.dune_forest import Forest

HOME = ROOT/'.external/dune_sessions'
WORDS = tuple(t for g in FIELDS[2] for t in g)


class Classroom:
    """Only reviewed lessons can replace official parameters. No saved per-move replay input."""

    def __init__(self, seed: int, arm: str = 'forest'):
        self.seed = seed
        self.school = Forest(arm)
        self.bank = {}
        self.model = SimpleNamespace()
        self.total = self.games = self.paid = self.game = self.turn = 0
        self.trial = self.query = self.mode = self.last = self.board = None
        self.correctable = False
        self.log = []

    def complete(self) -> bool:
        return bool(self.trial and not self.trial.pending and self.turn==16
                    and (self.game==2 or self.mode=='test'))

    def state(self) -> dict:
        s = self.trial
        t = self.school
        return dict(total=self.total,paid=self.paid,games=self.games,game=self.game,turn=self.turn,
            query=self.query,mode=self.mode,last=self.last,history=self.log,done=self.complete(),
            correctable=self.correctable,pending=bool(s and s.pending),
            paid_here=s.paid if s else 0,left=s.mask.bit_count() if s else 0,
            guess=divmod(s.guess.best,8) if s else None, width=s.state.width if s else 0,
            path=s.path if s else (),credit=s.audit[-1][0] if s else (),
            direct=bool(s and self.query[:2] and (self.query[0],self.query[1]) in t.shortcuts),
            sure=bool(s and single(s.mask,T) is not None and single(s.mask,H) is not None),
            tree=sum(map(len,t.maps.values()))//2,other=len(t.shortcuts)//2,
            bank=len(t.words),bytes=t.payload(),conflicts=t.count['conflict'])

    def _begin(self, e: dict, source: Source | None) -> None:
        text, mode = e['text'], e['signal']
        if (not isinstance(text,list) or len(text)!=3 or not all(isinstance(x,str) for x in text)
                or mode not in ('teach','test')):
            raise ValueError('无效的教学请求')
        u,v,t = [x.strip() for x in text]
        if u==v or u not in tuple(NAMES) or v not in tuple(NAMES) or not 0<len(t)<=160:
            raise ValueError('请选择两个不同视角并填写时间指令')
        if t in WORDS:
            cue = rotated()[t]
        else:
            if t not in self.bank:
                if source is not None:
                    e['key'] = source.encode(2,t)
                x,p = e['key']
                self.bank[t] = Cue(np.asarray(x,dtype=float),np.asarray(p,dtype=float))
            cue = self.bank[t]
        self.trial = deepcopy(self.school)
        self.query = [u,v,t]
        self.mode = mode
        self.trial.begin(u,v,cue)
        self.game = 1

    def apply(self, e: dict, source: Source | None = None) -> None:
        op = e['op']
        self.correctable = False
        if self.trial is None and op=='play':
            self._begin(e,source)
        s = self.trial
        if not s:
            raise ValueError('先开始一课')
        if op=='play':
            if self.turn==16 or s.pending:
                raise ValueError('还没有结算上一手')
            if self.turn==0:
                self.rng = random.Random(self.seed*1000+self.games)
                self.board = prefix(self.rng)
                s.open()
                for p in self.board.move_history:
                    s.push(p)
            b = self.board
            pair = tuple(menu(b,self.rng,2))
            a,buy = s.offer(pair)
            buy = buy and self.mode!='test'
            self.last = dict(pair=pair,a=a,stones=b.board.copy(),refs=[b.move_history[-k] for k in DEPTHS],
                             mark=None,margin=None)
            b.play(pair[a])
            s.push(pair[a])
            if source is not None:
                e.update(black=pair[a],white=source.reply(b.copy()),ask=buy)
            if e['black']!=pair[a] or e['ask']!=buy or type(e['white']) is not int or not 0<=e['white']<100:
                raise ValueError('旧走法或付款无法复现')
            b.play(e['white'])
            s.push(e['white'])
            self.last['white'] = e['white']
            self.total += 1
            self.turn += 1
            if self.turn==16:
                b.play(100)
                b.play(100)
                self.last['margin'] = b.score()['margin_black']
                self.games += 1
            if not buy:
                s.settle(None)
        elif op in ('mark','skip'):
            if not s.pending or self.mode!='teach':
                raise ValueError('没有待评选点')
            if op=='skip':
                s.settle(None)
            else:
                ok = e['correct']
                if type(ok) is not bool:
                    raise ValueError('需要正误判词')
                try:
                    s.settle(ok)
                except ValueError as error:
                    raise ValueError('判词和现有证据矛盾，请核对或放弃本课') from error
                self.last['mark'] = ok
                self.correctable = True
                self.paid += 1
        elif op=='next':
            if self.turn!=16 or self.complete() or s.pending:
                raise ValueError('不能开始第二盘')
            self.game,self.turn = 2,0
            self.last = self.board = None
        elif op in ('accept','discard'):
            if op=='accept' and (not self.complete() or self.mode=='test' or not s.paid):
                raise ValueError('只保存已付款且完整的教学课')
            if op=='accept':
                s.finish()
                # Drop diagnostic per-course list, any retained pointer to the last moves and prior.
                s.audit.clear()
                s.state.resize(8)
                self.school = s
            elif 0 < self.turn < 16:
                self.games += 1
            self.log.append(dict(query=self.query,paid=s.paid,mode=self.mode,left=s.mask.bit_count(),
                                 saved=op=='accept',complete=self.complete()))
            self.trial = self.query = self.mode = self.last = self.board = None
            self.game = self.turn = 0
        else:
            raise ValueError('未知操作')


class Journal(keel_live.Archive):
    def __init__(self, path: Path, seed: int, source):
        super().__init__(path,seed,source)
        if not self.records:
            self.tutor = Classroom(seed)
            self.version = self.pack(self.tutor,[])[:32].hex()

    def replay(self, records: list) -> Classroom:
        history = []
        for i,e in enumerate(records):
            if e['op']=='correct':
                if i==0 or records[i-1]['op']!='mark':
                    raise ValueError('只允许更正上一票')
                history[-1] = dict(op='mark',correct=not history[-1]['correct'])
            else:
                history.append(e)
        t = Classroom(self.seed)
        for e in history:
            t.apply(e)
        if records and records[-1]['op']=='correct':
            t.correctable = False
        return t

    def pack(self, tutor, records: list) -> bytes:
        # Parent constructs a placeholder service before this classroom is installed.
        if not isinstance(tutor,Classroom):
            return super().pack(tutor,records)
        payload = keel_live.canonical(dict(version='E28.1',seed=self.seed,records=records,
            last=tutor.state(),maps=tutor.school.maps,shortcuts=sorted(
            (a,b,k) for (a,b),k in tutor.school.shortcuts.items()), credits=tutor.school.credits,
            words=[(sha256(x).hexdigest(),h) for x,h in tutor.school.words.items()],
            partial=[(u,v,sha256(x).hexdigest(),m) for (u,v,x),m in tutor.school.partial.items()]))
        return sha256(payload).digest()+payload

    def view(self) -> dict:
        return dict(**super().view(),words=FIELDS[2],names=NAMES)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--name',default='personal')
    p.add_argument('--port',type=int,default=8828)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args = p.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]{1,32}',args.name) or not 1024<=args.port<=65535:
        raise ValueError('Invalid session or port')
    HOME.mkdir(parents=True,exist_ok=True)
    lookup = Source(args.device)
    keel_live.HTML = ROOT/'experiments/dune_tutor.html'
    try:
        keel_live.serve(Journal(HOME/(args.name+'.dat'),28901,lookup),args.port)
    finally:
        lookup.close()


if __name__=='__main__':
    main()
