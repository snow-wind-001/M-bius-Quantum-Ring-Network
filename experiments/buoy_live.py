"""Local E14 interactive routing from plain English and post-action Boolean feedback."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from experiments.buoy_cycle import schedule
from experiments.buoy_online import DATA, ROOT, SEEDS, inputs, restore, course, TRIPLES, truth, draw
from mqr.studies.buoy_archive import RoleReader, Session, load, save
from mqr.studies.compose_coach import observe_moves
from mqr.studies.compose_student import sign
from mqr.studies.stride_state import Encoder


class Live:
    def __init__(self, seed: int, checkpoint: Path | None, device: str = 'cuda'):
        event,self.forms = inputs()
        learner,_,self.titles,self.codes,self.root = restore(seed,event)
        self.encoder = Encoder(learner.parent.parent.parent,event)
        self.seed,self.device = seed,device
        self.network = None
        self.calls = 0
        self.resume(checkpoint)

    def resume(self, file: Path | None) -> None:
        state,n = (RoleReader('warm'),0) if file is None else load(file.read_bytes(),self.root)
        self.session = Session(state,self.titles,self.codes,n)

    def encode(self, text: str) -> np.ndarray:
        from mqr.studies.buoy_loop import intervene
        if self.network is None:
            import torch
            from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
            torch.set_num_threads(1)
            torch.set_float32_matmul_precision('highest')
            self.network = load_frozen(DEFAULT_MODEL,self.device)
        x,_,_ = intervene(*self.network,[text])
        self.calls += 1
        return x

    def handle(self, request: dict) -> dict:
        op = request['op']
        s = self.session
        effect = None
        if op=='ask':
            moves = request['histories']
            text = request['text']
            if (not isinstance(moves,list) or not 1<=len(moves)<=32 or
                    not isinstance(text,str) or not 1<=len(text)<=512):
                raise ValueError('One raw question, 1..32 histories')
            x = np.asarray(moves)
            if x.ndim!=2 or not 20<=x.shape[1]<=44:
                raise ValueError('20..44 moves per board')
            for i in range(0,len(moves),16):
                observe_moves(self.encoder.event,moves[i:i+16],(4,))
            frame = self.encoder.encode(x)
            return s.ask(text,frame.bits,request.get('teach',False),self.encode,self.seed)
        if op=='feedback':
            effect = s.settle(request['commitment'],request['correct'])
        elif op=='list':
            return dict(titles=self.titles)
        elif op!='status':
            raise ValueError('Unknown request')
        return dict(seed=self.seed,paid=s.reader.paid,clock=s.clock,programs=len(s.codes),
                    published=sum(r.choice is not None for r in s.reader.slots.values()),
                    outstanding=s.pending is not None,qwen_calls=self.calls,event=effect)


def demo() -> None:
    seed = SEEDS[0]
    now = perf_counter()
    f = Live(seed,DATA/f'buoy_{seed}_112.e14')
    prior = f.handle(dict(op='status'))
    ids,_,rules = course(seed)
    teacher = {TRIPLES[k]:r for k,r in zip(ids,rules)}
    _,records = schedule(seed)
    log = []
    with TemporaryDirectory() as tmp:
        for i,(pair,_,questions) in enumerate(records[:8]):
            _,_,text,k = questions[0]
            text = text.replace('will keep','is required to accept').replace('will drop','is required to ignore')
            ep = draw(815000000+i,i*2)
            res = f.handle(dict(op='ask',text=text,histories=ep.moves.tolist(),teach=True))
            a = np.where(np.array(res['answer'])=='A',1,-1)
            ep.play(a)
            b,reply = ep.reply()
            frame = f.encoder.encode(np.column_stack([ep.moves,reply]))
            options = np.stack([sign(f.encoder.old.book.score(frame.base,f.forms[0][j])) for j in (0,1)],1)
            ep.finish(options[np.arange(32),b])
            y = truth(ep.truth,teacher[pair[k]])
            v = ep.feedback(y,np.isin(np.arange(32),res['requested']))
            if ep.complete!=32 or ep.paid!=len(v):
                raise ArithmeticError('Unfinished game')
            status = (f.handle(dict(op='feedback',commitment=res['commitment'],correct=v[0]))
                      if v else f.handle(dict(op='status')))
            log.append(dict(phase=res['phase'],verdict=v,hits=int((a==y).sum()),**status))
            if i in (0,7):
                path = Path(tmp)/f'student{i}.e14'
                save(path,f.session.snapshot(f.root),f.root)
                f.resume(path)
                if status|dict(event=None)!=f.handle(dict(op='status')):
                    raise ArithmeticError('Unstable restart')
        checks = {'old':[0,0],'new':[0,0]}
        for i,(pair,_,qs) in enumerate(records[-8:]):
            ep = draw(815000900+i,24)
            for _,_,text,k in qs[:4]:
                y = truth(ep.truth,teacher[pair[k]])
                for group,phrase in [('old',text),('new',text.replace('will keep','is required to accept')
                                                     .replace('will drop','is required to ignore'))]:
                    res = f.handle(dict(op='ask',text=phrase,histories=ep.moves.tolist()))
                    if res['closed']!=(group=='old'):
                        raise ValueError('Unexpected closure')
                    a = np.where(np.asarray(res['answer'])=='A',1,-1)
                    checks[group][0]+=int((a==y).sum())
                    checks[group][1]+=len(y)
    result = dict(initial=prior,log=log,checks=checks,final=f.handle(dict(op='status')),
                  seconds=perf_counter()-now)
    (ROOT/'analysis/results/buoy_live.json').write_text(json.dumps(result,indent=2))
    print(result['initial'],result['final'],checks,result['seconds'])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--demo',action='store_true')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--seed',type=int,choices=SEEDS,default=SEEDS[0])
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    a = p.parse_args()
    if a.demo:
        if a.output or a.checkpoint or a.seed!=SEEDS[0] or a.device!='cuda':
            p.error('Fixed demonstration has no output argument')
        return demo()
    if a.output and (a.output.exists() or a.output.is_symlink() or not a.output.parent.is_dir()
                     or a.output.suffix!='.e14'):
        p.error('Choose a new .e14 path')
    f = Live(a.seed,a.checkpoint,a.device)
    for line in sys.stdin:
        try:
            req = json.loads(line)
            if not isinstance(req,dict):
                raise ValueError('Expected a JSON object')
            if req.get('op')=='publish':
                if not a.output:
                    raise ValueError('Missing output')
                save(a.output,f.session.snapshot(f.root),f.root)
                print(json.dumps(f.handle(dict(op='status'))|dict(saved=True)),flush=True)
                return
            if req.get('teach') and not a.output:
                raise ValueError('Teaching needs an unused output path')
            print(json.dumps(f.handle(req)),flush=True)
        except (ValueError,KeyError,RuntimeError,TypeError,ArithmeticError,OSError) as error:
            print(json.dumps(dict(error=str(error))),flush=True)


if __name__=='__main__':
    main()

