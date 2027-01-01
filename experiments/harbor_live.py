"""Real Qwen3 council questions with external verdicts, restartable JSON Lines and local teaching."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Callable

import numpy as np
import torch

from experiments.harbor_online import DATA, ROOT, SEEDS, TRIPLES, ancestor, course, digest, inputs
from experiments.stride_arena import draw
from experiments.tide_coach import Live as Native
from experiments.tide_live import manual
from mqr.studies import harbor_checkpoint, harbor_prompt, tide_language
from mqr.studies.compose_student import sign
from mqr.studies.harbor_coach import Coach
from mqr.studies.harbor_turn import ROUTES

ORIGIN = 609100000


class Live(Native):
    """Run a single accumulating student's protected council and old question interfaces."""

    def __init__(self, seed: int, checkpoint: Path | None, output: Path, device: str,
                 route: str = 'quarter', *, cover: bool = False):
        self.source, self.route, self.cover = seed, route, cover
        super().__init__(seed-2000, checkpoint, output, device, mode='early')

    def resume(self, checkpoint: Path | None, output: Path) -> None:
        if hasattr(self,'coach') and not self.coach.saved:
            raise RuntimeError('Publish previous progress first')
        if output.exists() or not output.parent.is_dir() or output.is_symlink() or output.suffix!='.e13':
            raise ValueError('Use a new .e13 path')
        if not hasattr(self,'prior'):
            self.prior, self.root = ancestor(self.source,self.event)
        self.coach = Coach(self.prior,self.root,self.event,checkpoint.read_bytes() if checkpoint else None,
                           self.route,cover=self.cover)
        self.output = output


def teach(live: Live, key: tuple, base: int, forms: list, judge: Callable,
          mid: Path | None = None) -> list:
    pos = live.coach.student
    if (key not in TRIPLES or len(set(pos.parent.preferred[list(key)]//4))!=3 or key in pos.ledger
            or pos.current is not None and pos.current!=key):
        raise ValueError('Choose an uncompleted topic with three distinct base intervals')
    trace = []
    for j in range(live.coach.status()['window'],12):
        ep = draw(base+j, 2*(j % 6))
        live.handle(dict(op='observe',histories=ep.moves.tolist(),teach=True))
        res = live.handle(dict(op='ask',question=harbor_prompt.bodies(key)[int(j>=8)]))
        a = np.where(np.asarray(res['answer'])=='A', 1,-1)
        ep.play(a)
        branch, reply = ep.reply()
        frame = live.coach.encoder.encode(np.column_stack([ep.moves,reply]))
        second = np.stack([sign(live.parent.source.book.score(frame.base,forms[0][2*(j%2)+i]))
                           for i in (0,1)],axis=1)
        ep.finish(second[np.arange(32),branch])
        req = res['requested']
        verdict = judge(ep,a,req)
        mask = np.isin(np.arange(32),req)
        labels = a.copy()
        labels[mask] = np.where(verdict,a[mask],-a[mask])
        if ep.feedback(labels,mask)!=verdict or ep.complete!=32 or ep.paid!=len(req):
            raise ArithmeticError('Feedback order changed')
        status = live.handle(dict(op='feedback',commitment=res['commitment'],correct=verdict))
        trace.append(dict(**status,rows=req,verdict=verdict,action=a.tolist()))
        if j==4 and mid is not None:
            checkpoint = live.output
            saved = live.handle(dict(op='publish'))
            live.resume(checkpoint,mid)
            if live.coach.status()!=dict(saved,saved=None):
                raise ArithmeticError('Incomplete restart')
    return trace


def unanimous(truth: np.ndarray, rule: tuple) -> np.ndarray:
    """Additional previously untrained symmetric table. Independent test layouts only."""
    a,b,c,_,s = rule
    votes = truth[:,:,:2].reshape(-1,10)[:,[a,b,c]]
    return s*np.where(np.abs(votes.sum(1))==3,1,-1)


def descriptions(parent, forms: list, completed: dict, current: tuple | None) -> dict:
    """Visible teaching options inferred from old registry entries, without a teacher calendar."""
    base = parent.parent.parent.source.book.base
    axes = {}
    for j, name in enumerate(('上半区', '白上', '右半区', '白右')):
        pos, exact = base.retrieve(forms[0][j])
        if not exact:
            raise ValueError('Missing public feature')
        axes[base.atoms.index(pos)] = name
    options = {}
    for key in TRIPLES:
        if key in completed or (current is not None and key != current):
            continue
        atoms = parent.preferred[list(key)]
        if len(set(atoms//4)) == 3:
            options[key] = '，'.join(f'{harbor_prompt.NAMES[i]} 第{int(a)//4+1}段{axes[a%4]}'
                                   for i,a in zip(key,atoms))
    return options


def demo(device: str, temp: Path) -> dict:
    seed = SEEDS.start
    start = perf_counter()
    ids, _, rules = course(seed)
    checkpoint = DATA/f'harbor_{seed}_64.e13'
    live = Live(seed,checkpoint,temp/'partial.e13',device)
    before = live.coach.status()
    old = list(live.prior.ledger)
    forms = inputs()[1]
    test = [draw(ORIGIN+900+i,24) for i in range(4)]

    def exam(previous: bool = False) -> dict:
        out, stats = [], np.zeros(3,dtype=int)
        for t in (range(128) if previous else range(64,72)):
            key = TRIPLES[ids[t]] if t<64 or not previous else old[t-64]
            prompt = (tide_language.bodies('U',*key) if previous and t>=64
                      else harbor_prompt.bodies(key)[2])
            for ep in (test[:1] if previous else test):
                live.handle(dict(op='observe',histories=ep.moves.tolist()))
                res = live.handle(dict(op='ask',question=prompt))
                a = np.where(np.array(res['answer'])=='A',1,-1)
                out.append(np.array([a,res['top_token']],dtype='<i8'))
                stats[0] += len(a)
                if not previous:
                    y = unanimous(ep.truth,rules[t])
                    stats[1] += int((a==y).sum())
                    stats[2] += int((res['top_token']==np.where(y>0,*live.ids)).sum())
        return dict(rows=int(stats[0]), sha=digest(np.concatenate(out,axis=1).tobytes()),
                    correct=None if previous else stats[1:].tolist())

    old1, pre = exam(True), exam()
    trace = []
    online = perf_counter()
    for t in range(64,72):
        def judge(ep,actions,req):
            return (actions[req]==unanimous(ep.truth,rules[t])[req]).tolist()
        trace.append(teach(live,TRIPLES[ids[t]],ORIGIN+12*(t-64),forms,judge,
                           temp/'last.e13' if t==64 else None))
    end = live.handle(dict(op='publish'))
    interact_seconds = perf_counter()-online
    live.resume(temp/'last.e13',temp/'next.e13')
    proof = live.handle(dict(op='verify', witnesses=[draw(ORIGIN+700+i).moves.tolist() for i in range(4)],
                             checks=[draw(ORIGIN+800+i,12).moves.tolist() for i in range(4)]))
    old2, post = exam(True), exam()
    if old1!=old2 or before['paid']+sum(r['paid'] for t in trace for r in t)!=end['paid']:
        raise ArithmeticError('Cumulative charges or previous answers changed')
    return dict(before=before,after=end,pre=pre,post=post,old_before=old1,old_after=old2,
                checkpoint=digest(checkpoint.read_bytes()),trace=trace,fold=proof,
                seconds=perf_counter()-start,online_seconds=interact_seconds)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cuda')
    p.add_argument('--seed',type=int,choices=SEEDS,default=SEEDS.start)
    p.add_argument('--route',choices=ROUTES,default='quarter')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--names',nargs=3,choices=harbor_prompt.NAMES)
    p.add_argument('--list-topics',action='store_true',help='Show eligible topics using the local student only')
    p.add_argument('--demo',action='store_true')
    p.add_argument('--cover', action='store_true',help='Check all four evidence counts before stopping')
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    if a.demo:
        if (a.names or a.output or a.checkpoint or a.seed!=SEEDS.start or a.route!='quarter'
                or a.list_topics or a.cover):
            p.error('The reproducible demo has its own files, policy and student')
        with TemporaryDirectory() as tmp:
            results = demo(a.device,Path(tmp))
        (ROOT/'analysis/results/harbor_live.json').write_text(json.dumps(results,allow_nan=False))
        print({k:v for k,v in results.items() if k not in ('trace','fold')})
        return
    if a.list_topics:
        if a.names or a.output:
            p.error('Topic listing is read only')
        event, forms = inputs()
        parent, root = ancestor(a.seed,event)
        ledger, current = {}, None
        if a.checkpoint:
            s, _ = harbor_checkpoint.load(a.checkpoint.read_bytes(),parent,root)
            ledger, current = s.ledger, s.current
            print('坐标选项 --route',s.route)
        for key,desc in descriptions(parent,forms,ledger,current).items():
            print('--names',*(harbor_prompt.NAMES[i] for i in key),'   ',desc)
        return
    if not a.output:
        p.error('Supply an unused --output path')
    live = Live(a.seed,a.checkpoint,a.output,a.device,a.route,cover=a.cover)
    if a.names:
        key = tuple(sorted(harbor_prompt.NAMES.index(n) for n in a.names))
        forms = inputs()[1]
        s = live.coach.student
        options = descriptions(s.parent,forms,s.ledger,s.current)
        if key not in options:
            p.error('请选择 --list-topics 列出的可用组合')
        print('旧判断为',options[key])
        print('可替换为三个不同的段号，保留各自判断方向。只看段内第一枚黑子，上半区 6–10，右半区 F–K。')
        print('按条件满足个数选择 A 或 B，每个个数的对应答案整题固定。')
        print('例如至少两项成立选 A，或只在三项判断一致时选 A。')
        base = ORIGIN+20000+(a.seed-SEEDS.start)*2000+12*TRIPLES.index(key)
        rows = teach(live,key,base,forms,lambda ep,actions,req: manual(ep.moves,actions,req))
        print(rows[-1]['decision'])
        print(live.handle(dict(op='publish')))
        return
    for line in sys.stdin:
        try:
            print(json.dumps(live.handle(json.loads(line)),allow_nan=False),flush=True)
        except (ValueError,TypeError,KeyError,RuntimeError,OSError,ArithmeticError) as exc:
            print(json.dumps(dict(error=str(exc))),flush=True)
    status = live.coach.status()
    if status['outstanding'] or status['unsaved'] or status['staged']:
        raise SystemExit('Unpublished session discarded. Resume the last saved file.')


if __name__ == '__main__':
    main()
