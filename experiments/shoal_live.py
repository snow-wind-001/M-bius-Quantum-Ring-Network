"""Local tutor for private revisions. No position, topic, or shift bit is sent."""
from __future__ import annotations

import argparse
from pathlib import Path
import re

import numpy as np

from experiments import keel_live
from experiments.lagoon_live import Tutor as Lesson, Source
from experiments.shoal_dialogue import ROOT, seven
from mqr.studies.lagoon_loop import TEXTS as OLD
from mqr.studies.shoal_loop import TEXTS
from mqr.studies.shoal_reserve import Reserved

HOME = ROOT/'.external/shoal_sessions'


class LiveSource(Source):
    def encode(self, text: str) -> list[float]:
        if self.qwen is None:
            from experiments.shoal_loop_views import ViewEncoder
            self.qwen = ViewEncoder(self.device)
        return self.qwen.encode((text,))[0].cpu().tolist()


class Tutor(Lesson):
    def __init__(self, seed: int):
        super().__init__(seed)
        self.model = Reserved()
        self.start_edit = 0
        self.before = None

    def state(self) -> dict:
        s = self.model
        return dict(game=self.number+1,turn=self.turn,last=self.last,active=self.text,
                    remaining=self.remaining,testing=self.testing,lesson=self.lesson,
                    pending=s.pending is not None,correctable=self.correctable,stages=self.stages,
                    total=s.meter['action'],paid=s.meter['paid'],spent=s.meter['paid']-self.start_paid,
                    approved=s.meter['accepted'],keys=sum(len(c.labels) for c in s.channels),
                    edits=s.meter['edit'],held=len(s.held),footprint=s.size()+s.reserve_bytes(),
                    current=[int(k)+1 for k in s.q] if self.text else [],before=self.before,
                    confidence=float(s.mass.max()) if s.mass is not None else None,
                    settled=s.settled,accepted=getattr(s,'accepted',False),
                    margin=self.board.score()['margin_black'] if self.board and self.board.game_over else None)

    def _begin(self, event: dict, source: Source | None) -> None:
        text = event['text']
        if not isinstance(text,list) or len(text)!=3 or not all(
                isinstance(msg,str) and 1<=len(msg.strip())<=180 for msg in text):
            raise ValueError('请填写三条短句，每条不超过 180 字')
        if event['signal'] not in ('train','test'):
            raise ValueError('未知课程')
        self.text = [msg.strip() for msg in text]
        self.testing = event['signal']=='test'
        for t in self.text:
            if t in seven() or t in self.bank:
                continue
            if source is not None:
                event.setdefault('extra',{})[t] = source.encode(t)
            self.bank[t] = np.asarray(event['extra'][t],dtype=np.float64)
        x = np.stack([self.bank[t] if t in self.bank else seven()[t] for t in self.text])
        if x.shape!=(3,1024) or not np.allclose(np.linalg.norm(x,axis=1),1.,atol=1e-6,rtol=0):
            raise ValueError('语义向量不符合要求')
        s = self.model
        self.start_paid = s.meter['paid']
        self.start_edit = s.meter['edit']
        self.remaining = 1 if self.testing else 3
        self.lesson += 1
        self.before = [int(v)+1 for v in s.infer(x[None])[0]]
        if self.testing:
            s.active = x
            s.q = tuple(k-1 for k in self.before)
            s.accepted = False
        else:
            s.begin(x)

    def _finish(self) -> None:
        super()._finish()
        if self.turn==16 and self.remaining==1 and self.model.pending is None:
            s = self.model
            s.q = tuple(map(int,s.infer(s.active[None])[0]))
            self.stages[-1].update(edits=s.meter['edit']-self.start_edit,
                                   initial=self.before,final=[j+1 for j in s.q])


class Archive(keel_live.Archive):
    """E25 journal, reusing the E16 atomic local file protocol."""
    def __init__(self, path: Path, seed: int, lookup):
        super().__init__(path,seed,lookup)
        if not self.records:
            self.tutor = Tutor(seed)
            self.version = self.pack(self.tutor,[])[:32].hex()

    def view(self) -> dict:
        return dict(**super().view(),texts=OLD+TEXTS)

    def replay(self, records: list) -> Tutor:
        commands = []
        for j,event in enumerate(records):
            if event['op']!='correct':
                commands.append(event)
            elif j and records[j-1]['op']=='mark':
                commands[-1] = dict(op='mark',correct=not commands[-1]['correct'])
            else:
                raise ValueError('只能更正刚才的判词')
        tutor = Tutor(self.seed)
        for event in commands:
            tutor.apply(event)
        if records and records[-1]['op']=='correct':
            tutor.correctable = False
        return tutor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--name',default='personal')
    parser.add_argument('--port',type=int,default=8825)
    parser.add_argument('--seed',type=int,default=25817)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args = parser.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]{1,32}',args.name) or not 1024<=args.port<=65535:
        raise ValueError('Invalid ledger name or port')
    HOME.mkdir(parents=True,exist_ok=True)
    source = LiveSource(args.device,False)
    keel_live.HTML = ROOT/'experiments/shoal_tutor.html'
    try:
        keel_live.serve(Archive(HOME/(args.name+'.dat'),args.seed,source),args.port)
    finally:
        source.close()


if __name__=='__main__':
    main()
