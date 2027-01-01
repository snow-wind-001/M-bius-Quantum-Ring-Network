"""E22 persistent human teaching with a real local GTP opponent and deterministic replay."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import re

import numpy as np

from experiments import estuary_live, keel_live
from experiments.keel_play import menu
from experiments.shore_live import Source, ROOT
from mqr.sayuri import SayuriGTPClient, discover_sayuri_paths
from mqr.studies.fjord_memory import Learner, restore
from mqr.studies.fjord_packet import Compact
from mqr.studies.estuary_agent import masks, Lesson

HOME = ROOT/'.external/fjord_sessions'


class Classroom(Source):
    """External resources stay outside the copied student and are never required for replay."""
    engine = None

    def reply(self, board) -> int:
        if self.engine is None:
            self.engine = SayuriGTPClient(*discover_sayuri_paths(),board_size=10,playouts=1)
        prob = self.engine.raw_policy(board)
        return max(board.legal_moves(include_pass=False),key=lambda i:(prob[i],-i))

    def close(self) -> None:
        if self.engine is not None:
            self.engine.close()
            self.engine = None


class Tutor(estuary_live.Tutor):
    def __init__(self, seed: int, *, compact: bool = False):
        super().__init__(seed)
        self.model = Compact(budget=8192) if compact else Learner()
        self.opening()
        self.calls = 0

    def apply(self, command: dict, lookup=None) -> dict:
        self._source,self._event,self._position = lookup,command,0
        try:
            result = super().apply(command,lookup)
            if self._position!=len(command.get('white',[])):
                raise ValueError('白棋回放长度不一致')
            return result
        finally:
            self._source = self._event = None

    def act(self, row: int, pair: tuple[int,int], choice: int) -> dict:
        before = self.board.move_history[-8:]
        stones = list(self.board.board)
        move = int(pair[choice])
        self.board.play(move)
        entries = self._event.setdefault('white',[])
        issued = sha256(bytes(self.board.move_history)).hexdigest()
        if self._source is not None:
            white = self._source.reply(self.board.copy())
            entries.append([issued,white])
        else:
            if self._position>=len(entries) or entries[self._position][0]!=issued:
                raise ValueError('白棋回放前提不一致')
            white = entries[self._position][1]
        self._position += 1
        if type(white) is not int or white not in self.board.legal_moves(include_pass=False):
            raise ValueError('非法应答')
        self.board.play(white)
        self.calls += 1
        self.model.observe(move)
        self.model.observe(white)
        self.round += 1
        if self.round==32:
            self.board.play(100)
            self.board.play(100)
        return dict(index=row+1,pair=pair,move=move,white=white,history=before,stones=stones)

    def ordinary(self, name: str, text: str) -> dict:
        a = self.model
        if name not in a.frozen or text!=a.current.text:
            return super().ordinary(name,text)
        points = menu(self.board,self.rng(10+2*self.round),2)
        order = self.rng(100+self.round//16*2+self.round%2).sample(range(8),8)
        i = order[self.round%16//2]
        q = a.ask(i,points,teach=False)
        a.settle(None)
        _,votes = masks(a.delay.rows,points)
        t = a.current
        z = Lesson(text,t.raw,[],{},.5).infer(t.counts,t.paid).signed
        other = int(round(.5+.5*float(z[i]@(2.*votes[0]-1.)),10)>.5)
        return dict(self.act(i,points,q.choice),shadow=points[other],name=name,text=text)

    def begin(self, event: dict, lookup) -> None:
        name = event['signal']
        a = self.model
        if isinstance(name,str) and name.strip() in a.standby:
            x,t,_ = restore(a.decode(a.standby[name.strip()]),a.lesson_type)
            a.activate(name.strip(),x,t.text,t.raw)
        super().begin(event,lookup)

    def state(self) -> dict:
        state = super().state()
        a = self.model
        known = {w:t.text for w,(_,t) in a.drafts.items()}
        for w,packet in a.standby.items():
            known[w] = json.loads(a.decode(packet)[512:].split(b'\n',1)[0])[0]
        state['sentences'].update(known)
        if isinstance(a,Compact):
            state['compact'] = True
        return dict(state,trial=len(known),paused=list(a.standby),resumed=a.resumed,
                    reserve=a.size(),committed_bytes=sum(a.payload().values()),
                    retired=list(a.frozen),closed=a.offers,engine_calls=self.calls)


class Archive(estuary_live.Archive):
    def __init__(self, path, seed: int, lookup, *, compact: bool = False):
        self.compact = compact
        self.loading = True
        super().__init__(path,seed,lookup)
        self.loading = False

    def replay(self, records: list) -> Tutor:
        events = []
        corrections = 0
        for i,event in enumerate(records):
            if event['op']!='correct':
                events.append(event)
                continue
            if i==0 or records[i-1]['op']!='mark':
                raise ValueError('没有待更正的判词')
            events[-1] = dict(event,op='mark',correct=not records[i-1]['correct'])
            corrections += 1
        pupil = Tutor(self.seed,compact=self.compact)
        for i,event in enumerate(events):
            # Reversing the last verdict can change the next unaided move. Branch the
            # game at that point and record a new answer, preserving both original events.
            amend = (not self.loading and i==len(events)-1 and records[-1]['op']=='correct')
            pupil.apply(event,self.lookup if amend else None)
            if amend:
                records[-1]['white'] = event['white']
        pupil.adjustments = corrections
        if records and records[-1]['op']=='correct':
            pupil.adjustable = False
        return pupil

    def pack(self, tutor: Tutor, records: list) -> bytes:
        body = keel_live.canonical(dict(version=22,seed=self.seed,records=records,last=tutor.state()))
        return sha256(body).digest()+body


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--name',default='personal')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--port',type=int,default=8822)
    parser.add_argument('--compact',action='store_true',help='Use a separate 8 KiB binary standby profile')
    args = parser.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]{1,48}',args.name) or not 1024<=args.port<=65535:
        raise ValueError('Invalid name or port')
    HOME.mkdir(parents=True,exist_ok=True,mode=0o700)
    source = Classroom(args.device)
    suffix = '.packet.e22' if args.compact else '.e22'
    archive = Archive(HOME/(args.name+suffix),22083,source,compact=args.compact)
    original = keel_live.HTML
    try:
        keel_live.HTML = ROOT/'experiments/fjord_tutor.html'
        keel_live.serve(archive,args.port)
    except KeyboardInterrupt:
        print('已保存在本机。')
    finally:
        keel_live.HTML = original
        source.close()


if __name__=='__main__':
    main()
