"""E19. Local teaching of private address transformations and phrase correction."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import re

import numpy as np

from experiments import keel_live, sail_live
from experiments.shore_text import Language, OUT as TEXT, ROOT
from mqr.studies.shore_dialogue import Dialogue

HOME = ROOT/'.external/shore_sessions'


def split(value: str) -> tuple[str,int]:
    """Only the name and the publicly supplied input index reach the student."""
    if not isinstance(value,str) or not 1<=len(value.strip())<=32:
        raise ValueError('请填写代号')
    parts = value.strip().split('/')
    if len(parts)!=2 or not parts[0].strip() or not re.fullmatch('[1-8]',parts[1]):
        raise ValueError('请使用代号和 1 到 8 的起点')
    return parts[0].strip(),int(parts[1])-1


class Source:
    def __init__(self, device: str):
        self.values = json.loads(TEXT.read_text()) if TEXT.exists() else dict(keys={},margins={})
        self.device,self.engine = device,None

    def value(self, kind: str, text: str):
        data = self.values[kind]
        if text not in data:
            if self.engine is None:
                self.engine = Language(self.device)
            batch = self.engine.keys if kind=='keys' else self.engine.margins
            data[text] = batch([text])[0]
        return data[text]


class Player(Dialogue):
    def __init__(self):
        super().__init__()
        self.new_key = None

    def offer(self, text: str, signal: str, pair: tuple[int,int]):
        name,index = split(signal)
        x = self.names.get(name,self.new_key)
        self.new_key = None
        return self.decide(name,x,index,text,self.semantic(text),pair)


class Tutor(keel_live.Tutor):
    def __init__(self, seed: int):
        super().__init__(seed)
        self.model = Player()
        self.model.semantic = self.bank.__getitem__
        self.adjustable = False
        self.opening()

    def apply(self, command: dict, lookup=None) -> dict:
        if command['op']=='play':
            if self.model.pending or self.board.game_over:
                raise ValueError('请先结算当前回合')
            name,_ = split(command['signal'])
            raw = command['text']
            if not isinstance(raw,str) or not 1<=len(raw.strip())<=300:
                raise ValueError('请填写短指令')
            text = raw.strip()
            if name not in self.model.names:
                x = command['key'] if lookup is None else lookup.value('keys',name)
                self.model.new_key = np.asarray(x,dtype=float)
                command['key'] = self.model.new_key.tolist()
            if text not in self.bank:
                m = command['margin'] if lookup is None else lookup.value('margins',text)
                self.bank[text] = command['margin'] = float(m)
        self.adjustable = command['op']=='mark'
        return super().apply(command,lookup)

    def state(self) -> dict:
        a = self.model
        data = {}
        if a.active:
            record = a.book[a.active]
            _,w = record.posterior()
            chosen = int(w.argmax())
            path = [] if chosen==len(record.maps) else list(record.source[chosen])
            z = a.read(a.active)
            data = dict(path=path,prob=float(w[chosen]),count=len(record.maps),
                        predictions=[int(i)+1 if c>=.80 else None for i,c in zip(z.argmax(1),z.max(1))],
                        visits=record.visits.tolist())
        if self.previous:
            text = self.previous['text']
            data.update(far=a.belief(text,self.bank[text])<0,votes=a.votes.get(text,0))
        return dict(game=self.number+1,turn=self.round,history=self.board.move_history,stones=self.board.board,
                    pending=a.pending is not None,last=self.previous,latest=self.latest,
                    adjustable=self.adjustable,total=a.moves+int(a.pending is not None),paid=a.paid,
                    meanings=sum(a.votes.values()),correct=self.verdicts,skips=self.passes,
                    names=list(a.names),active=a.active,learned=data,
                    score=self.board.score()['margin_black'] if self.board.game_over else None)


class Archive(sail_live.Archive):
    """Keep a private append-only receipt history. Revisions reapply all original inputs."""
    def replay(self, records: list) -> Tutor:
        commands = []
        for event in records:
            if event['op']=='correct':
                if not commands or commands[-1]['op']!='mark':
                    raise ValueError('没有可更正的判词')
                commands[-1] = dict(op='mark',correct=not commands[-1]['correct'])
            else:
                commands.append(event)
        pupil = Tutor(self.seed)
        for event in commands:
            pupil.apply(event)
        return pupil

    def pack(self, tutor: Tutor, records: list) -> bytes:
        body = keel_live.canonical(dict(version=19,seed=self.seed,records=records,last=tutor.state()))
        return sha256(body).digest()+body


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--name',default='personal')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--port',type=int,default=8819)
    args = parser.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]{1,48}',args.name) or not 1024<=args.port<=65535:
        raise ValueError('Invalid name or port')
    HOME.mkdir(parents=True,exist_ok=True,mode=0o700)
    archive = Archive(HOME/(args.name+'.e19'),19083,Source(args.device))
    original = keel_live.HTML
    try:
        keel_live.HTML = ROOT/'experiments/shore_tutor.html'
        keel_live.serve(archive,args.port)
    except KeyboardInterrupt:
        print('已保存在本机。')
    finally:
        keel_live.HTML = original


if __name__=='__main__':
    main()
