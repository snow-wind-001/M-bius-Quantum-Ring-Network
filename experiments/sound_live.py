"""E18 teaching on the current board. Profile changes preserve older paid evidence."""
from __future__ import annotations

import argparse
from hashlib import sha256
import re

import torch

from experiments import keel_live, sail_live
from experiments.keel_live import ROOT, FrontEnd, canonical
from experiments.sound_confirm import Check
from experiments.sound_count_follow import ASK
from mqr.studies.sound_route import Routed

HOME = ROOT/'.external/sound_sessions'


def split_alias(value: str) -> tuple[str,str]:
    parts = value.split('/')
    if len(parts)>2 or any(not p.strip() for p in parts):
        raise ValueError('用单个斜线分隔代号和修饰词')
    return parts[0].strip(),parts[1].strip() if len(parts)>1 else ''


class Coach(Routed):
    def offer(self, text: str, signal: str, pair: tuple[int,int]):
        return super().offer(text,*split_alias(signal),pair)


class CountCoach(Check):
    def offer(self, text: str, signal: str, pair: tuple[int,int]):
        return super().offer(text,*split_alias(signal),pair)


class LocalLanguage(FrontEnd):
    @torch.no_grad()
    def quantity(self, phrase: str) -> int:
        """Match the eight-way count extraction in sound_count_check on one phrase."""
        if self.model is None:
            self.model = keel_live.Language(self.device)
        model,tok = self.model.model,self.model.tokenizer
        seq = tok(ASK+phrase+' = ',return_tensors='pt',add_special_tokens=False).to(model.device)
        ids = [tok.encode(str(i),add_special_tokens=False) for i in range(8)]
        if any(len(code)!=1 for code in ids):
            raise ArithmeticError('Non-atomic digit')
        logits = model.lm_head(model.model(**seq,use_cache=False).last_hidden_state[:,-1])
        return int(logits[0,[code[0] for code in ids]].argmax().item())


class Tutor(keel_live.Tutor):
    """Independent conventions and quantity practice on one chronological board."""
    def __init__(self, seed: int):
        super().__init__(seed)
        self.model = Coach(self.bank.__getitem__)
        self.shelf = Coach(self.bank.__getitem__)
        self.numeric = CountCoach(self.bank.__getitem__,{},'checked')
        self.return_to = 0
        self.profile = 0
        self.adjustable = False
        self.opening()

    def apply(self, command: dict, lookup=None) -> dict:
        op = command['op']
        if op in ('swap','quantity'):
            if self.model.pending:
                raise ValueError('请先处理待判回合')
            prior = self.model
            if op=='swap':
                if self.profile==2:
                    raise ValueError('请先退出数量练习')
                self.profile ^= 1
                self.model,self.shelf = self.shelf,self.model
            else:
                if self.profile==2:
                    self.profile = self.return_to
                else:
                    self.return_to,self.profile = self.profile,2
                self.model,self.numeric = self.numeric,self.model
            self.model.semantic = self.bank.__getitem__
            self.model.delay.rows[:] = prior.delay.rows
            self.adjustable = False
            self.latest = 'swap'
            self.previous = None
            return self.state()
        if op=='play':
            if not isinstance(command['signal'],str) or len(command['signal'].strip())>32:
                raise ValueError('请给历史落点取一个代号')
            _,mod = split_alias(command['signal'])
            if self.profile==2 and mod and mod not in self.model.features:
                if self.model.pending or self.board.game_over:
                    raise ValueError('请先完成当前判词或开新局')
                value = command.get('quantity') if lookup is None else lookup.quantity(mod)
                if type(value) is not int or not 0<=value<8:
                    raise ValueError('数量读数无效')
                command['quantity'] = self.model.features[mod] = value
        self.adjustable = op=='mark'
        return super().apply(command,lookup)

    def state(self) -> dict:
        a,b,c = self.model,self.shelf,self.numeric
        numeric = self.profile==2
        active = a.confirmed if numeric else a.router.active
        extra = dict(formula=a.formula,disabled=sorted(a.disabled),reading=None) if numeric else {}
        commitment = None
        if self.previous:
            key = self.previous['text'],*split_alias(self.previous['signal'])
            row = a.book[key]
            commitment = dict(candidates=int(row.plausible().sum()),paid=row.paid,code=row.saved,
                              sharing=key[2] in active)
            if numeric:
                extra['reading'] = a.features.get(key[2])
        return dict(game=self.number+1,turn=self.round,history=self.board.move_history,stones=self.board.board,
                    pending=a.pending is not None,last=self.previous,latest=self.latest,profile=self.profile,
                    adjustable=self.adjustable,total=a.moves+b.moves+c.moves+int(a.pending is not None),
                    paid=a.paid+b.paid+c.paid,correct=self.verdicts,skips=self.passes,signals=sorted(a.address),
                    commitment=commitment,active=sorted(active),paid_here=a.paid,**extra,
                    registered=len(a.changes),score=self.board.score()['margin_black']
                    if self.board.game_over else None)


class Archive(sail_live.Archive):
    """Atomic local journal. Corrections replay the most recent review only."""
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
        body = canonical(dict(version=18,seed=self.seed,records=records,last=tutor.state()))
        return sha256(body).digest()+body


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--name',default='personal')
    p.add_argument('--port',type=int,default=8818)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args = p.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]{1,48}',args.name) or not 1024<=args.port<=65535:
        raise ValueError('Invalid session or port')
    HOME.mkdir(parents=True,exist_ok=True,mode=0o700)
    archive = Archive(HOME/(args.name+'.e18'),18072,LocalLanguage(args.device))
    original = keel_live.HTML
    try:
        keel_live.HTML = ROOT/'experiments/sound_tutor.html'
        keel_live.serve(archive,args.port)
    except KeyboardInterrupt:
        print('教学进度保存在本机。')
    finally:
        keel_live.HTML = original


if __name__=='__main__':
    main()
