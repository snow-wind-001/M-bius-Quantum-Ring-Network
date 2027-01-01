"""E24 personal semantic memory lab. No address or topic metadata enters the model."""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import re

import numpy as np

from experiments import keel_live
from experiments.inlet_live import Archive as BaseArchive,Lab
from experiments.lagoon_study import ROOT,menus,prefix
from mqr.studies.lagoon_agent import embeddings
from mqr.studies.lagoon_guard import StudentWithGuard
from mqr.studies.lagoon_loop import TEXTS

HOME = ROOT/'.external/lagoon_sessions'


class Source(Lab):
    def encode(self, text: str) -> list[float]:
        if self.qwen is None:
            from experiments.lagoon_loop import Encoder
            self.qwen = Encoder(self.device)
        return self.qwen.encode((text,))[0].cpu().tolist()


class Tutor:
    def __init__(self, seed: int):
        self.seed = seed
        self.number = self.turn = self.lesson = self.skips = self.correct = 0
        self.model = StudentWithGuard()
        self.bank = {}
        self.last = self.board = self.text = None
        self.correctable = self.testing = False
        self.remaining = 0
        self.start_paid = 0
        self.stages = []

    def state(self) -> dict:
        s = self.model
        return dict(game=self.number+1,turn=self.turn,last=self.last,active=self.text,
                    remaining=self.remaining,testing=self.testing,lesson=self.lesson,
                    pending=s.pending is not None,correctable=self.correctable,stages=self.stages,
                    total=s.meter['action'],paid=s.meter['paid'],spent=s.meter['paid']-self.start_paid,
                    approved=s.meter['accepted'],blocks=sum(len(c.blocks) for c in s.channels),
                    constraints=s.meter['constraints'],footprint=s.size(),
                    current=[int(k)+1 for k in s.q] if self.text else [],
                    confidence=float(s.mass.max()) if s.mass is not None else None,
                    settled=s.settled,accepted=getattr(s,'accepted',False),
                    margin=self.board.score()['margin_black'] if self.board and self.board.game_over else None)

    def _begin(self, event: dict, source: Source | None) -> None:
        text = event['text']
        if not isinstance(text,list) or len(text)!=3 or not all(
                isinstance(msg,str) and 1<=len(msg.strip())<=180 for msg in text):
            raise ValueError('请填写三条短句，每条不超过 180 字')
        self.text = [msg.strip() for msg in text]
        self.testing = event['signal']=='test'
        for t in self.text:
            if t in embeddings() or t in self.bank:
                continue
            if source is not None:
                event.setdefault('extra',{})[t] = source.encode(t)
            self.bank[t] = np.asarray(event['extra'][t],dtype=np.float64)
        x = np.stack([self.bank[t] if t in self.bank else embeddings()[t] for t in self.text])
        self.start_paid = self.model.meter['paid']
        self.remaining = 1 if self.testing else 3
        self.lesson += 1
        if self.testing:
            self.model.active = x
            self.model.q = tuple(map(int,self.model.stored(x[None,:])[0]))
            self.model.accepted = False
        else:
            self.model.begin(x)

    def _finish(self) -> None:
        s = self.model
        if self.turn==16 and self.remaining==1 and s.pending is None:
            if not self.testing:
                s.finish()
            self.stages.append(dict(lesson=self.lesson,spent=s.meter['paid']-self.start_paid,
                                    text=self.text,accepted=s.accepted,testing=self.testing))

    def apply(self,event: dict, lookup: Source | None = None) -> None:
        op = event['op']
        s = self.model
        self.correctable = False
        if op=='play':
            if s.pending is not None or self.turn>=16:
                raise ValueError('请先提交判词或开下一局')
            if not self.turn:
                if not self.remaining:
                    self._begin(event,lookup)
                self.rng = random.Random(self.seed*10**6+self.number)
                self.board = prefix(self.rng)
                s.open_game()
                for p in self.board.move_history:
                    s.push(p)
            b = self.board
            options = menus(b,self.rng)
            offer = s.act(options)
            move = options[0][offer.action]
            self.last = dict(before=list(b.board),history=b.move_history[-32:],
                             actual=list(options[0]),move=move,mark=None,
                             pair=list(options[offer.ask]) if offer.ask is not None else None,
                             proposal=offer.prediction)
            b.play(move)
            if lookup is not None:
                event.update(reply=lookup.reply(b.copy()),action=move,ask=offer.ask,guess=offer.prediction)
            if (event['action']!=move or event['ask']!=offer.ask or event['guess']!=offer.prediction
                    or type(event['reply']) is not int or not 0<=event['reply']<100):
                raise ValueError('行动档案不一致')
            b.play(event['reply'])
            self.last['white'] = event['reply']
            s.push(move)
            s.push(event['reply'])
            self.turn += 1
            if self.turn==16:
                b.play(100)
                b.play(100)
            if offer.ask is None:
                s.receipt(None)
            self._finish()
        elif op in ('mark','skip'):
            if s.pending is None:
                raise ValueError('没有待结算的判词')
            if op=='mark':
                if type(event.get('correct')) is not bool:
                    raise ValueError('请选择对或错')
                s.receipt(event['correct'])
                self.correct += int(event['correct'])
                self.last['mark'] = event['correct']
                self.correctable = True
            else:
                s.receipt(None)
                self.skips += 1
            self._finish()
        elif op=='next':
            if self.turn!=16 or s.pending is not None:
                raise ValueError('本局尚未完成')
            self.number += 1
            self.turn = 0
            self.remaining -= 1
            self.last = self.board = None
            if not self.remaining:
                self.text = None
        else:
            raise ValueError('未知操作')


class Archive(BaseArchive):
    """Independent private journal. Restore pre-update decisions without re-querying White."""
    def __init__(self,path: Path,seed: int,lookup):
        keel_live.Archive.__init__(self,path,seed,lookup)
        if not self.records:
            self.tutor = Tutor(seed)
            self.version = self.pack(self.tutor,[])[:32].hex()

    def view(self) -> dict:
        return dict(**keel_live.Archive.view(self),texts=TEXTS)

    def replay(self, records: list) -> Tutor:
        events = []
        for i,event in enumerate(records):
            if event['op']!='correct':
                events.append(event)
            elif i and records[i-1]['op']=='mark':
                events[-1] = dict(op='mark',correct=not events[-1]['correct'])
            else:
                raise ValueError('只能更正刚才的一次判断')
        tutor = Tutor(self.seed)
        for event in events:
            tutor.apply(event)
        if records and records[-1]['op']=='correct':
            tutor.correctable = False
        return tutor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--name',default='personal')
    parser.add_argument('--port',type=int,default=8824)
    parser.add_argument('--seed',type=int,default=24817)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args = parser.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]{1,32}',args.name):
        raise ValueError('Invalid ledger name')
    HOME.mkdir(parents=True,exist_ok=True)
    source = Source(args.device,False)
    keel_live.HTML = ROOT/'experiments/lagoon_tutor.html'
    try:
        keel_live.serve(Archive(HOME/(args.name+'.dat'),args.seed,source),args.port)
    finally:
        source.close()


if __name__=='__main__':
    main()
