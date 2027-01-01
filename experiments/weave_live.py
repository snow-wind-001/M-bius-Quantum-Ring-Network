"""Two local Qwen processes teach a named student solely by grading selected Go moves."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from experiments.factor_live_test import TASKS as PREVIOUS
from experiments.weave_arena import Arena, cells, targets
from experiments.weave_online import DATA, inputs, ROOT, version, TEST_LAGS
from experiments.weave_switch import schedule
from mqr.studies.weave_checkpoint import load
from mqr.studies.weave_language import bodies, NAMES

SEED = 9501


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Teacher:
    """No access to student internals at decision time."""
    def __init__(self, src: Path, output: Path, new: bool):
        self.proc = subprocess.Popen([sys.executable,'-B','-m','experiments.weave_coach',
                                      '--base' if new else '--checkpoint',str(src),'--mode','banks',
                                      '--output',str(output),'--seed',str(SEED),'--device','cuda'],
                                     cwd=ROOT, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def request(self, op: str, **args) -> dict:
        self.proc.stdin.write(json.dumps(dict(op=op, **args))+'\n')
        self.proc.stdin.flush()
        answer = json.loads(self.proc.stdout.readline())
        if 'error' in answer:
            raise ValueError(answer)
        return answer

    def close(self) -> None:
        self.proc.stdin.close()
        if self.proc.wait(timeout=120)!=0:
            raise RuntimeError('Teacher process exited abnormally')

    def sample(self, events: list, prompt: str) -> list:
        rows = []
        for ep in events:
            r = self.request('predict', question=prompt, histories=ep.moves.tolist())
            if r['requested']:
                raise ArithmeticError('Charged exam')
            rows.extend([[1 if a=='A' else -1,top] for a,top in zip(r['answer'], r['top_token'])])
        return rows

    def train(self, data: list, nick: int, y: np.ndarray) -> dict:
        self.request('begin')
        trace = []
        for i, ep in enumerate(data):
            question = bodies('T' if i<5 else 'P', nick)
            r = self.request('act', question=question, histories=ep.moves.tolist())
            a = np.array([1 if t=='A' else -1 for t in r['answer']])
            actual = ep.commit(a)
            if [g.move_history[-1] for g in actual] != r['point']:
                raise RuntimeError('Action not executed')
            idx = np.array(r['requested'],dtype=int)
            correct = (a[idx] == targets(ep.moves[idx], y)).tolist()
            reply = self.request('feedback', commitment=r['commitment'], correct=correct)
            if reply['paid']!=len(idx):
                raise ArithmeticError('Bill')
            trace.append(dict(histories=ep.moves.tolist(), a=a.tolist(), top=r['top_token'],
                              rows=idx.tolist(), feedback=correct, paid=reply['paid']))
        release=self.request('publish')
        return dict(trace=trace, decision=release)


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--save', type=Path)
    args=parser.parse_args()
    if args.save and (args.save.suffix!='.e9' or args.save.exists() or args.save.is_symlink()):
        raise ValueError('Choose an unused .e9 path')
    source=DATA/'factor_live_8501.e8'
    start_hash=digest(source)
    _,_,tables,names=schedule(SEED)
    arena=Arena(SEED,inputs()[0])
    exams=[arena.draw(n) for n in TEST_LAGS]
    schedule_= [[arena.draw(n) for n in (2,6,10,6,2,10)] for _ in names]
    questions=[q for _,x,y in PREVIOUS for q in (x,y)]
    records, stops = [],[]
    t0=perf_counter()
    with TemporaryDirectory() as tmp:
        origin=source
        for a,b in [(0,20),(20,32)]:
            dst=Path(tmp)/f'end_{b}.e9'
            server=Teacher(origin,dst,a==0)
            try:
                stops.append(server.request('status'))
                if not a:
                    old=[server.sample(exams,q) for q in questions]
                else:
                    if server.sample(exams,bodies('T',names[0]))!=mid:
                        raise ArithmeticError('Changed on restart')
                for i in range(a,b):
                    record=server.train(schedule_[i], names[i],tables[i])
                    records.append(record)
                    d=record['decision']
                    print(i+1,d['operation'],d['labels'],d['policy_event'],d['bank'],d['total'],flush=True)
                if not a:
                    mid=server.sample(exams,bodies('T',names[0]))
                else:
                    after=[server.sample(exams,q) for q in questions]
                    if old != after:
                        raise ArithmeticError('Old NAND or NOR decisions changed')
                    terminal=[]
                    for i,nick in enumerate(names):
                        prompts=[bodies(f,nick) for f in 'TPH']
                        prompts.append(f'Under the {NAMES[nick]} rule, does this opening qualify?')
                        terminal.append([server.sample(exams,q) for q in prompts])
                    stops.append(server.request('status'))
            finally:
                server.close()
            origin=dst
        restored=load(origin.read_bytes(),version())
        if (start_hash!=digest(source) or restored.paid!=sum(x['decision']['labels'] for x in records)
                or stops[1]['total']!=records[19]['decision']['total']):
            raise ArithmeticError('Mismatch at restart')
        final_hash=digest(origin)
        if args.save:
            with args.save.open('xb') as f:
                f.write(origin.read_bytes())
    truth=tables[:,cells(np.vstack([ep.moves[:,:4] for ep in exams]))]
    scores=np.asarray(terminal)
    hits=(scores[:,:,:,0]==truth[:,None,:]).mean(2)
    native=(scores[:,:,:,1]==np.where(truth[:,None,:]>0,362,425)).mean(2)
    pub=np.array([t['decision']['operation']=='add' for t in records])
    info=dict(seed=SEED, old=start_hash, digest=final_hash, stages=stops, names=names,
              teaching=records, tables=tables.tolist(), exams=[x.moves.tolist() for x in exams],
              former=old, after=after, restart=mid, answers=terminal, hits=hits.tolist(),
              native=native.tolist(),seconds=perf_counter()-t0)
    (ROOT/'analysis/results/weave_live.json').write_text(json.dumps(info,separators=(',',':'),allow_nan=False)+'\n')
    print('total, published, all, published, native',stops[-1]['total'],sum(pub),
          hits.mean(0),hits[pub].mean(0),native.mean(0))


if __name__=='__main__':
    main()
