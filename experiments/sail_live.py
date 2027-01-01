"""E17. Local human teaching, optional diagnostic openings, and replayable feedback."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from threading import Lock

from experiments import keel_live
from experiments.keel_live import FrontEnd, ROOT, canonical
from mqr.go import GoBoard
from mqr.studies.sail_agent import Learner
from mqr.studies.sail_calibration import PAIR
from mqr.studies.sail_guard import Guard

HOME = ROOT/'.external/sail_sessions'


class Tutor(keel_live.Tutor):
    """Live games use the fixed-eight filter. Calibration has its own isolated board."""
    def __init__(self, seed: int):
        super().__init__(seed)
        self.model = Learner(self.bank.__getitem__,seed%4,'deep')
        self.opening()
        self.guard = Guard()
        self.proposal = None
        self.result = None
        self.good = 0
        self.adjustable = False

    def state(self) -> dict:
        a = self.model
        record = dict(game=self.number+1,turn=self.round,history=self.board.move_history,
                      stones=self.board.board,pending=a.pending is not None or self.proposal is not None,
                      last=self.proposal or self.previous,adjustable=self.adjustable,
                      total=a.moves+int(a.pending is not None),paid=a.paid+self.guard.count,
                      correct=self.verdicts+self.good,skips=self.passes,latest=self.latest,
                      capacity=len(a.delay.rows),signals=sorted(a.lags),phrases=len(a.sides),
                      switches=a.switches,anchors=len(a.sealed),probe=self.guard.count,
                      attempt=(len(self.guard.probe.bits)+1 if self.proposal else 0),
                      result=self.result,score=self.board.score()['margin_black']
                      if self.board.game_over else None)
        return record

    def prepare(self) -> None:
        history,choice = self.guard.ask()
        b = GoBoard(10)
        for p in history:
            b.play(p)
        text,signal = self.guard.key
        self.proposal = dict(text=text,signal=signal,move=PAIR[choice],history=history,
                             pair=PAIR,stones=b.board,verdict=None)
        self.latest = 'probe'

    def apply(self, command: dict, lookup=None) -> dict:
        op = command['op']
        self.adjustable = op=='mark'
        if op=='train':
            if self.guard.key or self.model.pending or self.board.game_over:
                raise ValueError('请先结束当前回合')
            text,signal = command['text'],command['signal']
            if (not isinstance(text,str) or not isinstance(signal,str) or
                    not 1<=len(text.strip())<=300 or not 1<=len(signal.strip())<=32):
                raise ValueError('请填写短指令和代号')
            self.result = None
            self.guard.start((text.strip(),signal.strip()))
            self.prepare()
        elif self.proposal:
            if op=='skip':
                self.guard.cancel()
                self.proposal = None
                self.passes += 1
                self.latest = 'cancel'
            elif op=='mark':
                key = self.guard.key
                test = self.guard.probe
                out = self.guard.settle(command['correct'])
                self.good += int(command['correct'])
                if out is None:
                    self.prepare()
                else:
                    # Commit the whole posterior, not a permanent one-hot truth.
                    self.proposal = None
                    self.model.accept(key,test.q.reshape(8,2))
                    self.result = dict(code=out[0],event=out[1],text=key[0],signal=key[1],n=len(test.bits))
                    self.latest = 'learn'
            else:
                raise ValueError('请先校准或退出校准')
        else:
            if op in ('play','next'):
                self.result = None
            return super().apply(command,lookup)
        return self.state()


class Archive(keel_live.Archive):
    """Retain the E16 transaction writer and origin checks, with an independent format."""
    def __init__(self, path: Path, seed: int, lookup):
        self.path,self.lookup,self.gate = path,lookup,Lock()
        if path.is_symlink():
            raise ValueError('Refusing a linked file')
        data = path.read_bytes() if path.exists() else None
        if data is not None:
            if data[:32]!=sha256(data[32:]).digest():
                raise ValueError('Damaged ledger')
            obj = json.loads(data[32:])
            seed,self.records = obj['seed'],obj['records']
        else:
            self.records = []
        self.seed = seed
        self.tutor = self.replay(self.records)
        result = self.pack(self.tutor,self.records)
        if data is not None and result!=data:
            raise ValueError('Incompatible session')
        self.version = result[:32].hex()

    def replay(self, records: list) -> Tutor:
        final = []
        for command in records:
            if command['op']=='correct':
                if not final or final[-1]['op']!='mark':
                    raise ValueError('没有可更正的上一条判词')
                final[-1] = dict(op='mark',correct=not final[-1]['correct'])
            else:
                final.append(command)
        tutor = Tutor(self.seed)
        for command in final:
            tutor.apply(command)
        return tutor

    def pack(self, tutor: Tutor, records: list) -> bytes:
        body = canonical(dict(version=17,seed=self.seed,records=records,last=tutor.state()))
        return sha256(body).digest()+body


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--name',default='personal')
    parser.add_argument('--port',type=int,default=8817)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    args = parser.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]{1,48}',args.name) or not 1024<=args.port<=65535:
        raise ValueError('Invalid session or port')
    HOME.mkdir(parents=True,exist_ok=True,mode=0o700)
    session = Archive(HOME/(args.name+'.e17'),17072,FrontEnd(args.device))
    original = keel_live.HTML
    try:
        keel_live.HTML = ROOT/'experiments/sail_tutor.html'
        keel_live.serve(session,args.port)
    except KeyboardInterrupt:
        print('已保存到本机。')
    finally:
        keel_live.HTML = original


if __name__=='__main__':
    main()
