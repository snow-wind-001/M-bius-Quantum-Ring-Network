"""E34. Personal teaching with a same-evidence comparator and independent, unrevealed tests."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import random
import re
from types import SimpleNamespace

import numpy as np

from experiments import keel_live, prism_classroom as prev
from experiments import loom_classroom as room
from experiments.prism_query import options, LEFT, RIGHT
from mqr.studies.loom_filter import OrthogonalDelay, unit
from mqr.studies.quay_memory import text_key
from mqr.studies.quay_student import Student
from mqr.studies.quay_late import Late

HOME = room.ROOT/'.external/quay_sessions'


class Tutor:
    """Two isolated learners. Only the transfer policy chooses training actions or questions."""

    def __init__(self, seed: int, policy: str = 'A'):
        if policy not in ('A','D'):
            raise ValueError('Unknown teaching policy')
        self.policy = policy
        self.seed = seed
        self.bank = {}
        self.vectors = {}
        self.model = SimpleNamespace()
        self.student = Late(self.bank,{}) if policy=='D' else Student(self.bank,{})
        self.cold = Late(self.bank,{},'cold') if policy=='D' else Student(self.bank,{},'cold')
        self.fees = {}
        self.tests = {}
        self.correctable = self.testing = False
        self.total = self.exams = self.designed = 0
        self.last = None

    def state(self) -> dict:
        s = self.student
        view = None if self.last is None else self.last.copy()
        waiting = self.testing or s.pending is not None
        if waiting:
            for k in ('move','reply','reference','options'):
                view.pop(k,None)
        def row(key):
            return dict(words=[v for _,v in key],fee=self.fees[key],exam=self.tests.get(key,[0,0,0]))
        saved = [row(key) for key in s.memory.keys]
        return dict(saved=saved,paid=s.paid,axes=len(s.axes),total=self.total,games=self.total//16,
                    used=s.memory.nbytes,slots=len(s.memory.rows),designed=self.designed,
                    growth=len(s.stage.rows) if s.stage is not None else 0,
                    forced=s.stage.forced if s.stage is not None else 0,
                    weight=s.belief.mass.tolist() if s.belief is not None else [],
                    current=[v for _,v in s.key] if s.key else None,
                    fee=self.fees.get(s.key,0),current_exam=self.tests.get(s.key,[0,0,0]),
                    audits=sum(v[2] for v in self.tests.values()),exams=self.exams,
                    totals=np.sum([[0,0,0],*self.tests.values()],axis=0).tolist(),
                    pending=waiting,testing=self.testing,last=view,correctable=self.correctable)

    def encode(self, event: dict, live, test: bool) -> tuple:
        words = event['text']
        if not isinstance(words,list) or len(words)!=2 or any(
                type(t) is not str or not 0<len(t.strip())<=120 for t in words):
            raise ValueError('请填写两条描述，每条不超过 120 字')
        key = tuple((j,t.strip()) for j,t in enumerate(words))
        table = event.setdefault('encodings',{})
        vec = []
        for j,v in key:
            if (j,v) in self.bank:
                vec.append(self.vectors[j,v])
                continue
            if live is not None:
                table[str(j)] = live.encode(j,v)
            x = np.asarray(table[str(j)],dtype=float)
            if x.shape!=(6,) or not np.isfinite(x).all():
                raise ValueError('文本通道无效')
            if not test:
                self.vectors[j,v] = x
                self.bank[j,v] = int(x.argmax())
            vec.append(x)
        return key,text_key(*vec),[int(x.argmax()) for x in vec]

    def mark(self, event: dict) -> None:
        skip = event['op']=='skip'
        label = None if skip else event['correct']
        if not skip and type(label) is not bool:
            raise ValueError('请选择一个合法点')
        self.correctable = not skip
        self.last['status'] = '本题跳过'
        if self.testing:
            if not skip:
                row = self.tests.setdefault(self.test_key,[0,0,0])
                point = self.last['options'][int(label)]
                row[0] += int(self.last['move']==point)
                row[1] += int(self.last['reference']==point)
                row[2] += 1
                self.last['status'] = '盲测命中' if self.last['move']==point else '盲测未命中'
            self.testing = False
            return
        step = self.student.settle(label)
        self.cold.settle(label)
        if not skip:
            k = self.student.key
            self.fees[k] = self.fees.get(k,0)+1
            self.designed += int(self.last['options']!=self.last['probe'])
            self.last.update(step=step,status='已教乙' if label else '已教甲')

    def apply(self, event: dict, live=None) -> None:
        op,s,c = event['op'],self.student,self.cold
        if self.testing or s.pending is not None:
            if op not in ('mark','skip'):
                raise ValueError('请先点评或跳过')
            self.mark(event)
            return
        self.correctable = False
        if op=='seal':
            if s.stage is None:
                raise ValueError('需要有效点评才能封存')
            s.seal()
            c.seal()
            return
        if op not in ('ask','teach','test'):
            raise ValueError('无此操作')
        test = op=='test'
        key,address,channels = self.encode(event,live,test)
        if test:
            if not s.memory.keys and (s.stage is None or key!=s.key):
                raise ValueError('请先教学。封存后可盲测新说法')
            self.exams += 1
            self.test_key = key
            self.testing = True
            rng = random.Random(100000000+self.seed+self.exams)
            b = room.prefix(rng)
            past = [b.move_history[-i] for i in room.LAGS]
        else:
            if s.stage is not None and key!=s.key:
                raise ValueError('请先封存当前课')
            if key in s.memory.keys:
                raise ValueError('已封存原文只可盲测')
            if len(s.memory.keys)>=36:
                raise ValueError('本册已满 36 门，请另开课堂')
            for student in (s,c):
                student.addresses[key] = address
                student.listen(key)
            if self.total%16==0:
                self.rng = random.Random(self.seed+self.total//16)
                self.board = room.prefix(self.rng)
                self.ring = OrthogonalDelay()
                for p in self.board.move_history:
                    self.ring.push(p)
            b,rng = self.board,self.rng
            past = self.ring.query(room.LAGS)
        actual = room.menu(b,rng,2)
        w = room.whitening()
        x = room.raw(b,actual,past)@w
        lag = room.LAGS[channels[1]]
        self.last = dict(words=[v for _,v in key],options=actual,probe=actual,board=list(b.board),
                         channel=channels[0],lag=lag,ref=past[channels[1]],test=test)
        if test:
            def predict(student):
                if key==student.key and student.stage is not None:
                    read = student.w
                else:
                    read = student.memory.read([key],{**student.addresses,key:address})[0]
                return actual[int(read@x>0.)]
            self.last.update(move=predict(s),reference=predict(c),reply=None,status='盲测待评分')
            return
        choice,ask = s.propose(x,force=op=='teach')
        comp,_ = c.propose(x,force=True)
        if ask and op=='ask' and (s.belief.n<12 or self.policy=='D'):
            pts,contrasts = options(b,actual,past,100*(self.seed+self.total//16)+self.total%16,w)
            best = s.select(contrasts,self.total) if self.policy=='D' else s.design(contrasts)
            self.last['probe'] = [pts[LEFT[best]],pts[RIGHT[best]]]
            c.pending = (True,c.belief.predict(unit(contrasts[best])))
        if not ask:
            s.settle(None)
            c.settle(None)
        p = actual[choice]
        b.play(p)
        if live is not None:
            event.update(black=p,white=live.reply(b.copy()),probe=self.last['probe'])
        reply = event['white']
        if (event['black']!=p or self.last['probe']!=event['probe'] or
                type(reply) is not int or reply not in b.legal_moves(include_pass=False)):
            raise ValueError('动作或比较回放不一致')
        b.play(reply)
        self.ring.push(p)
        self.ring.push(reply)
        self.total += 1
        if self.total%16==0:
            b.play(100)
            b.play(100)
        self.last.update(move=p,reference=actual[comp],reply=reply,status='待点评' if ask else '未提问')


class Journal(keel_live.Archive):
    def __init__(self, path: Path, seed: int, lookup, policy: str = 'A'):
        self.policy = policy
        super().__init__(path,seed,lookup)
        if not self.records:
            self.tutor = Tutor(seed,self.policy)
            self.version = self.pack(self.tutor,[])[:32].hex()

    def view(self) -> dict:
        return dict(**super().view(),policy=self.policy)

    def replay(self, records: list) -> Tutor:
        effective = []
        for event in records:
            if event['op']=='correct':
                if not effective or effective[-1]['op']!='mark':
                    raise ValueError('只能更正刚才的点评')
                effective[-1] = dict(effective[-1],correct=not effective[-1]['correct'])
            else:
                effective.append(event)
        t = Tutor(self.seed,self.policy)
        for event in effective:
            t.apply(event)
        return t

    def pack(self, tutor, records: list) -> bytes:
        if not isinstance(tutor,Tutor):
            return super().pack(tutor,records)
        body = keel_live.canonical(dict(seed=self.seed,format=34 if self.policy=='A' else '34D',
                                        records=records,state=tutor.state()))
        return sha256(body).digest()+body


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--name',default='personal')
    parser.add_argument('--port',type=int,default=8834)
    parser.add_argument('--policy',choices=('A','D'),default='A')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args = parser.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]{1,32}',args.name) or not 1024<=args.port<=65535:
        raise ValueError('Invalid local archive')
    HOME.mkdir(parents=True,exist_ok=True)
    source = prev.Live(args.device)
    keel_live.HTML = room.ROOT/'experiments/quay_tutor.html'
    try:
        suffix = '.e34d' if args.policy=='D' else '.e34'
        keel_live.serve(Journal(HOME/(args.name+suffix),34193,source,args.policy),args.port)
    finally:
        source.close()


if __name__=='__main__':
    main()
