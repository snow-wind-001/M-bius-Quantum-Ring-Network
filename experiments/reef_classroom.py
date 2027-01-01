"""User-facing E29 journal. One student, an explicit choice of teacher interface per lesson."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import random
import re

from experiments import keel_live
from experiments import reef_live as base
from experiments.reef_stream import cues
from mqr.studies.reef_guided import Guided
from mqr.studies.reef_review import feasible


class Tutor(base.Tutor):
    """A committed played move and a separately committed question on the same board."""

    def __init__(self, seed: int):
        super().__init__(seed)
        self.school = Guided()
        self.guidance = False

    def state(self) -> dict:
        return dict(**super().state(),guidance=bool(self.trial and self.guidance))

    def _begin(self, e: dict, source: base.Source | None) -> None:
        q = e.get('text')
        if (not isinstance(q,list) or len(q)!=3 or not all(isinstance(x,str) for x in q)
                or any(t.strip() not in tuple(base.old.NAMES) for t in q[:2])):
            raise ValueError('必须选择两个单字母视角')
        self.guidance = e['signal']=='guide'
        original = e['signal']
        if self.guidance:
            e['signal'] = 'teach'
        try:
            super()._begin(e,source)
        finally:
            e['signal'] = original
        # Preserve exact identities even if distinct free text gives identical probe outputs.
        token = self.trial.current[2].vector.tobytes()
        t = self.query[2]
        for bank in (cues(),self.bank):
            if any(k!=t and v.vector.tobytes()==token for k,v in bank.items()):
                raise ValueError('与另一条指令产生了相同语义特征，请改换说法')
        self.trial.choice = 'guided' if self.guidance else 'passive'

    def apply(self, e: dict, source: base.Source | None=None) -> None:
        if e['op']!='play':
            mode = self.guidance
            super().apply(e,source)
            if e['op'] in ('accept','discard'):
                self.log[-1]['guided'] = mode
                self.school.review = None
                self.guidance = False
            return
        self.correctable = False
        if self.trial is None:
            self._begin(e,source)
        s = self.trial
        if self.turn==16 or s.pending:
            raise ValueError('请先结算当前问题')
        if self.turn==0:
            self.rng = random.Random(self.seed*1000+self.games)
            self.board = base.old.prefix(self.rng)
            self.extra = random.Random(291300000+sum((i+1)*p for i,p in enumerate(self.board.move_history)))
            s.open()
            for p in self.board.move_history:
                s.push(p)
        b = self.board
        pair = tuple(base.old.menu(b,self.rng,2))
        a,buy = s.request(b,pair,self.extra,base.old.menu)
        buy = buy and self.mode!='test'
        question,answer,j = s.review if buy else (pair,a,0)
        self.last = dict(pair=question,a=answer,real=pair,played=a,alternative=bool(j),stones=b.board.copy(),
                         refs=[b.move_history[-k] for k in base.old.DEPTHS],mark=None,margin=None)
        b.play(pair[a])
        s.push(pair[a])
        if source is not None:
            e.update(black=pair[a],white=source.reply(b.copy()),ask=buy,review=[*question,answer])
        if (e['black']!=pair[a] or e['ask']!=buy or type(e['white']) is not int or
                not 0<=e['white']<100 or e['review']!=[*question,answer]):
            raise ValueError('实走或教学问题无法复现')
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


class Journal(base.Journal):
    """Keep correction semantics and verify old accepted scores across restart."""

    def __init__(self, path: Path, seed: int, source):
        keel_live.Archive.__init__(self,path,seed,source)
        if not self.records:
            self.tutor = Tutor(seed)
            self.version = self.pack(self.tutor,[])[:32].hex()

    def pack(self, tutor, records: list) -> bytes:
        if isinstance(tutor,Tutor) and not feasible(tutor.school):
            raise ValueError('历史判词不能同时成立，本课未保存。请核对视角和时间约定。')
        return super().pack(tutor,records)

    def replay(self, records: list) -> Tutor:
        events = []
        for i,e in enumerate(records):
            if e['op']=='correct':
                if i==0 or records[i-1]['op']!='mark':
                    raise ValueError('只能更正上一票')
                events[-1] = dict(op='mark',correct=not events[-1]['correct'])
            else:
                events.append(e)
        t = Tutor(self.seed)
        for e in events:
            t.apply(e)
        if records and records[-1]['op']=='correct':
            t.correctable = False
        return t


def main() -> None:
    opts = argparse.ArgumentParser()
    opts.add_argument('--name',default='personal')
    opts.add_argument('--port',type=int,default=8829)
    opts.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    args = opts.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]{1,32}',args.name) or not 1024<=args.port<=65535:
        raise ValueError('Invalid ledger name or port')
    base.HOME.mkdir(exist_ok=True,parents=True)
    source = base.Source(args.device)
    keel_live.HTML = base.study.ROOT/'experiments/reef_tutor.html'
    try:
        keel_live.serve(Journal(base.HOME/(args.name+'.review'),29901,source),args.port)
    finally:
        source.close()


if __name__=='__main__':
    main()
