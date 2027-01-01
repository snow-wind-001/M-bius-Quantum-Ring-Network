"""Personal E33 Go lessons. Only one pair is ever graded. Exam grades cannot update the model."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import re

import numpy as np

from experiments import keel_live, loom_classroom as room
from experiments import prism_language as lang
from experiments.prism_query import MAX_QUESTIONS, LEFT, RIGHT, choose, options, redirect
from mqr.go import GoBoard
from mqr.studies.prism_threshold import Guarded
from mqr.studies.prism_words import DECK, TACTIC, HISTORY

HOME = room.ROOT/'.external/prism_sessions'


class Live(room.Live):
    def encode(self, r: int, text: str) -> list:
        if any(text in group for group in (TACTIC, HISTORY)[r]):
            lang.load()
            with np.load(lang.FILE, allow_pickle=False) as f:
                return f['scores'][DECK.index(text)].tolist()
        return super().encode(r,text)


class Tutor(room.Tutor):
    """Toggle between asking about the committed move, a useful alternative, and blind scoring."""

    def __init__(self, seed: int):
        super().__init__(seed)
        self.student = Guarded(self.bank)
        self.testing = False
        self.exams = {}
        self.designed = 0

    def state(self) -> dict:
        data = super().state()
        s = self.student
        for row in data['saved']:
            row['exam'] = list(self.exams.get(tuple(row['words']),[0,0]))
        return dict(data, pending=data['pending'] or self.testing, testing=self.testing,
                    active=bool(s.active), designed=self.designed,
                    audits=sum(v[1] for v in self.exams.values()),
                    current_exam=list(self.exams.get(tuple(data['current'] or ()),[0,0])))

    def apply(self, event: dict, live: Live | None = None) -> None:
        op = event['op']
        s = self.student
        if self.testing:
            if op not in ('mark','skip'):
                raise ValueError('请先给盲测打分或跳过')
            self.correctable = False
            if op=='mark':
                if type(event['correct']) is not bool:
                    raise ValueError('请选择一个点')
                hit = self.last['options'][int(event['correct'])]==self.last['move']
                row = self.exams.setdefault(tuple(self.last['words']),[0,0])
                row[1] += 1
                row[0] += int(hit)
                self.correctable = True
                self.last['status'] = '盲测命中' if hit else '盲测未命中'
            else:
                self.last['status'] = '盲测跳过'
            self.testing = False
            return
        if op=='mark':
            super().apply(event,live)
            idx = int(event['correct'])
            self.designed += int(self.last['probe']!=self.last['options'])
            self.last['status'] = '已教 '+('乙' if idx else '甲')
            return
        super().apply(event,live)
        if op not in ('ask','teach','test'):
            return
        actual = self.last['options']
        self.last['probe'] = list(actual)
        self.last['admitted'] = bool(s.active)
        if op=='test':
            self.testing = True
            self.last['status'] = '盲测待评分'
            return
        if s.pending is None:
            return
        # The human receives the original decision-time board even if white has already replied.
        game, t = divmod(self.total-1,16)
        b = GoBoard(10)
        for p in self.board.move_history[:32+2*t]:
            b.play(p)
        if list(b.board)!=self.last['board']:
            raise ValueError('决策棋面校验失败')
        past = [b.move_history[-k] for k in room.LAGS]
        if op=='ask' and s.n<MAX_QUESTIONS:
            pts,x = options(b,actual,past,100*(self.seed+game)+t,room.whitening())
            j = choose(s,x)
            self.last['probe'] = [pts[LEFT[j]],pts[RIGHT[j]]]
        # In the journal True always denotes preference for the second displayed point.
        redirect(s,room.raw(b,self.last['probe'],past)@room.whitening())
        if live is not None:
            event['probe'] = list(self.last['probe'])
        if self.last['probe']!=event['probe']:
            raise ValueError('回放问题与原始问题不同')


class Journal(keel_live.Archive):
    def __init__(self, path: Path, seed: int, lookup):
        super().__init__(path,seed,lookup)
        if not self.records:
            self.tutor = Tutor(seed)
            self.version = self.pack(self.tutor,[])[:32].hex()

    def replay(self, records: list) -> Tutor:
        edited = []
        for row in records:
            if row['op']=='correct':
                if not edited or edited[-1]['op']!='mark':
                    raise ValueError('只能更正当前点评')
                edited[-1] = dict(op='mark',correct=not edited[-1]['correct'])
            else:
                edited.append(row)
        t = Tutor(self.seed)
        for row in edited:
            t.apply(row)
        return t

    def pack(self, tutor, records: list) -> bytes:
        if not isinstance(tutor,Tutor):
            return super().pack(tutor,records)
        data = keel_live.canonical(dict(version=33,seed=self.seed,state=tutor.state(),records=records))
        return sha256(data).digest()+data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--name',default='personal')
    parser.add_argument('--port',type=int,default=8833)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    a = parser.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]{1,32}',a.name) or not 1024<=a.port<=65535:
        raise ValueError('Invalid name or port')
    HOME.mkdir(parents=True,exist_ok=True)
    source = Live(a.device)
    keel_live.HTML = room.ROOT/'experiments/prism_tutor.html'
    try:
        keel_live.serve(Journal(HOME/(a.name+'.e33'),33393,source),a.port)
    finally:
        source.close()


if __name__=='__main__':
    main()
