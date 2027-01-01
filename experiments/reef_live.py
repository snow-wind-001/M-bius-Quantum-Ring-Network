"""E29 teaching room with causal receipts, compiled semantics and independent backups."""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import re

import json

from experiments import dune_live as old
from experiments import keel_live
from experiments.dune_classroom import validate
from experiments.reef_stream import cues, UNSEEN, study
from mqr.studies.reef_stream import Stream, shrink
from mqr.studies.reef_compact import make_cue
from mqr.studies.reef_words import TRAIN

HOME = study.ROOT/'.external/reef_sessions'
WORDS = tuple(a+b for a,b in zip(TRAIN,UNSEEN,strict=True))


class Source(old.Source):
    """Use the current language observations, never the marking convention."""

    def encode(self, r: int, text: str) -> list:
        if self.encoder is None:
            from experiments.reef_probes import Probes
            self.encoder = Probes(self.device)
        return self.encoder.encode(text)


class Tutor(old.Classroom):
    def __init__(self, seed: int, arm: str='stream'):
        super().__init__(seed)
        self.school = Stream(arm)
        self.first = None

    def _begin(self, e: dict, source: Source | None) -> None:
        text,mode = e['text'],e['signal']
        if (not isinstance(text,list) or len(text)!=3 or not all(isinstance(x,str) for x in text)
                or mode not in ('teach','test')):
            raise ValueError('无效的教学请求')
        u,v,t = [x.strip() for x in text]
        if u==v or u not in old.NAMES or v not in old.NAMES or not 0<len(t)<=160:
            raise ValueError('请选择两个不同的视角并填写指令')
        if t in cues():
            cue = cues()[t]
        else:
            if t not in self.bank:
                if source is not None:
                    e['key'] = source.encode(2,t)
                cue = shrink(make_cue(*e['key']))
                self.bank[t] = cue
            cue = self.bank[t]
        self.query = [u,v,t]
        self.mode = mode
        self.trial = deepcopy(self.school)
        self.trial.begin(u,v,cue)
        self.game = 1
        self.first = [int(cue.options.argmax()),self.trial.guess.best//8,
                      self.school._key(cue) is not None]

    def state(self) -> dict:
        return dict(**super().state(),first=self.first if self.trial else None,
                    learned=len(self.school.index),step=round(self.school.memory.last,8),
                    numerical=self.school.memory.size())


class Journal(old.Journal):
    """Rebuild the exact student from saved projections and white responses even offline."""

    def __init__(self, path: Path, seed: int, source: Source):
        keel_live.Archive.__init__(self,path,seed,source)
        if not self.records:
            self.tutor = Tutor(seed)
            self.version = self.pack(self.tutor,[])[:32].hex()

    def replay(self, records: list) -> Tutor:
        history = []
        for i,e in enumerate(records):
            if e['op']=='correct':
                if i==0 or records[i-1]['op']!='mark':
                    raise ValueError('只能更正上一票')
                history[-1] = dict(op='mark',correct=not history[-1]['correct'])
            else:
                history.append(e)
        t = Tutor(self.seed)
        for e in history:
            t.apply(e)
        if records and records[-1]['op']=='correct':
            t.correctable = False
        return t

    def pack(self, tutor, records: list) -> bytes:
        if not isinstance(tutor,Tutor):
            return keel_live.Archive.pack(self,tutor,records)
        validate(tutor.school)
        record = super().pack(tutor,records)
        m = tutor.school.memory
        stamp = sha256(b''.join(v.tobytes() for v in (m.gram,m.shared,m.counts,m.sums))).hexdigest()
        obj = json.loads(record[32:])
        obj.update(version='E29.1',stateDigest=stamp)
        payload = keel_live.canonical(obj)
        return sha256(payload).digest()+payload

    def view(self) -> dict:
        return dict(**keel_live.Archive.view(self),words=WORDS,names=old.NAMES)


def main() -> None:
    opts = argparse.ArgumentParser()
    opts.add_argument('--name',default='personal')
    opts.add_argument('--port',type=int,default=8829)
    opts.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    args = opts.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]{1,32}',args.name) or not 1024<=args.port<=65535:
        raise ValueError('Invalid ledger name or port')
    HOME.mkdir(exist_ok=True,parents=True)
    source = Source(args.device)
    keel_live.HTML = study.ROOT/'experiments/reef_tutor.html'
    try:
        keel_live.serve(Journal(HOME/(args.name+'.dat'),29901,source),args.port)
    finally:
        source.close()


if __name__=='__main__':
    main()
