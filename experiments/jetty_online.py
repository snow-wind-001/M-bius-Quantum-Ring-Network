"""E15. End-to-end settlement and training. No gradient from the evaluation panel."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.bridge_qwen import load_frozen, DEFAULT_MODEL
from experiments.jetty_stream import SEEDS, HEADERS, MAPPING, QUESTIONS, DATA, panels, prepare, digest
from mqr.studies.jetty_loop import Online, Student, Text, loss, read_mail

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/'analysis/jetty_plan.md'
MODES = ('live','copy','direct','even','pure','fresh')
STAGES = 'ABNUH'


class Session:
    extra = False

    def configure(self, model, tokenizer):
        self.text = Text.encode(model, tokenizer, HEADERS, MAPPING, QUESTIONS)

    def __init__(self, seeds: tuple, device: str, workers: int):
        self.seeds = seeds
        self.n = len(seeds)
        self.device = device
        t = perf_counter()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            train, test, meta, *extra = zip(*pool.map(prepare, seeds, [self.extra]*len(seeds)))
        if self.extra:
            self.new = list(zip(*extra[0]))
            self.new_test = np.stack(extra[1])
        self.train = list(zip(*train))
        self.test = np.stack(test)
        self.panels = {length: tuple(np.stack(a) for a in zip(*(panels(s,length) for s in seeds)))
                       for length in (4,64)}
        self.meta = dict(streams=meta, preparation_s=perf_counter()-t)
        print('prepared',self.n,self.meta['preparation_s'],flush=True)
        t = perf_counter()
        model, tokenizer = load_frozen(DEFAULT_MODEL, device)
        self.configure(model, tokenizer)
        self.meta.update(encoding_s=perf_counter()-t, prefix=self.text.diagnostics,
                         frozen=sum(p.numel() for p in model.parameters()),
                         torch=torch.__version__, device=torch.cuda.get_device_name() if device=='cuda' else 'cpu')
        self.ids = torch.arange(self.n,device=device)
        print('encoding',self.meta['prefix'],flush=True)

    def reset(self):
        self.student = Student(list(self.seeds), self.text.heading.shape[-1]).to(self.device)
        self.opt = Online(self.student)

    def inputs(self,*args):
        return tuple(torch.as_tensor(x,device=self.device,dtype=torch.long) for x in args)

    @torch.no_grad()
    def examine(self, mode: str, stage: int, length: int = 4, rename: bool = False) -> dict:
        mail, sender, tone, answer, layout = self.panels[length]
        x,k,q = self.inputs(mail.reshape(-1,length,3),sender.ravel(),2*stage+tone.ravel())
        if rename:
            x = x.clone()
            x[:,:,1] += 2
        idx = self.ids.repeat_interleave(128)
        beta = self.student.masses(self.text)[idx]
        if mode=='even':
            beta = torch.ones_like(beta)
        h = read_mail(x,k,beta,self.text.value)
        # Identical (student, command, h) triples have identical evaluation scores.
        key = torch.stack((idx.float(),q.float(),h),1).cpu().numpy()
        _, first, back = np.unique(key,axis=0,return_index=True,return_inverse=True)
        values = []
        for a in self.inputs(first)[0].split(256):
            s, h2, _ = self.student(self.text,idx[a],x[a],k[a],q[a],mode)
            if not torch.allclose(h2,h[a],atol=1.e-6):
                raise ArithmeticError('Context changed by grouping')
            values.append(s.cpu().numpy())
        score = np.concatenate(values)[back].reshape(self.n,128)
        pick = (score>0).astype(int)
        i = np.arange(self.n)[:,None]
        action = self.test[i,layout,0,pick]
        y = self.test[i,layout,1,answer]
        oracle = self.test[i,layout,0,answer]
        # Adjacent pairs reverse the instruction, flipping bit 3 or 2 changes one sender.
        col = np.arange(128)[None,:]
        relevant = pick[i, col ^ (8 >> sender)]
        other = pick[i, col ^ (4 << sender)]
        return dict(route=(pick==answer).mean(1).tolist(), hit=(action==y).mean((1,2)).tolist(),
                    old=(oracle==y).mean((1,2)).tolist(), flip=(relevant!=pick).mean(1).tolist(),
                    command=(pick!=pick[:,np.arange(128)^1]).mean(1).tolist(),
                    stable=(other==pick).mean(1).tolist(),
                    decisions=[np.packbits(p).tobytes().hex() for p in pick])

    def transact(self, mode: str, t: int) -> dict:
        m,k,q,target,g = zip(*self.train[t])
        start = perf_counter()
        x = self.inputs(np.stack(m),k,q)
        score, h, path = self.student(self.text,self.ids,*x,mode)
        pick = (score.detach()>0).long().cpu().numpy()
        infer = perf_counter()-start
        receipt = [trial.submit(int(p)) for trial,p in zip(g,pick)]
        t0 = perf_counter()
        evidence, verdict, hits = zip(*receipt)
        y = torch.tensor(evidence,device=self.device)
        total = loss(score,y).sum()
        total.backward()
        grad = self.student.w.grad.detach().norm(dim=2)
        gain = self.student.gain.grad
        dg = (gain.abs().tolist() if gain is not None else [0.]*self.n)
        if not torch.isfinite(grad).all() or not torch.isfinite(total):
            raise ArithmeticError('Invalid action gradient')
        step = self.opt.update(y)
        if not torch.isfinite(step).all():
            raise ArithmeticError('Invalid step')
        update = perf_counter()-t0
        data = dict(pick=pick.tolist(),target=list(target),bit=verdict,hits=hits,evidence=evidence,
                    infer_s=infer,learn_s=update,step=step.tolist(),grad=grad.tolist(),gain_grad=dg,
                    memory=h.tolist(),logits=score.tolist())
        if path is not None:
            data['response'] = path[1].detach().norm(dim=1).tolist()
        return data

    def run(self, mode: str, smoke: bool = False) -> dict:
        t0 = perf_counter()
        self.reset()
        rows, learn, retention = [],[],[]
        for j in range(1 if smoke else 4):
            if mode=='fresh':
                self.reset()
            curve = []
            for u in range(1 if smoke else 4):
                if mode in ('live','fresh'):
                    curve.append(self.examine(mode,j)['route'])
                for t in range(4):
                    rows.append(self.transact(mode,16*j+4*u+t))
            if mode in ('live','fresh'):
                curve.append(self.examine(mode,j)['route'])
                learn.append(curve)
            if mode=='live':
                retention.append([self.examine(mode,a)['route'] for a in range(j+1)])
        def tests(branch):
            d = {STAGES[j]: self.examine(branch,j) for j in range(5)}
            for j in (0,4):
                d[STAGES[j]+'64'] = self.examine(branch,j,64)
            d['changed'] = self.examine(branch,4,64,True)
            return d
        results = {} if mode=='fresh' else {mode:tests(mode)}
        if mode=='live':
            results['cut'] = tests('cut')
        params = self.student
        with torch.no_grad():
            weights = params.masses(self.text)
            if not smoke and mode=='live' and not self.extra:
                path = DATA/'jetty_live.npz'
                np.savez(path,w=params.w.cpu().numpy(),gain=params.gain.cpu().numpy(),
                         steps=self.opt.steps.cpu().numpy(),seeds=self.seeds,
                         **{f'p{i}_{j}':m.cpu().numpy() for i,slot in enumerate(self.opt.slots)
                            for j,m in enumerate(slot)})
                self.meta['checkpoint'] = digest(path.read_bytes())
                # Strict reload. Confirm same decisions, scores are not transferred from the archive.
                with np.load(path,allow_pickle=False) as z:
                    self.reset()
                    for key in ('w','gain'):
                        getattr(self.student,key).copy_(torch.as_tensor(z[key],device=self.device))
                    self.opt.steps.copy_(torch.as_tensor(z['steps'],device=self.device))
                    for i,slot in enumerate(self.opt.slots):
                        for j,m in enumerate(slot):
                            m.copy_(torch.as_tensor(z[f'p{i}_{j}'],device=self.device))
                if self.examine('live',4,64)!=results['live']['H64']:
                    raise ArithmeticError('Restart changed outcomes')
        print(mode,round(perf_counter()-t0,2),{k:round(np.mean(v['H64']['hit']),4)
                                               for k,v in results.items()},flush=True)
        return dict(rows=rows,curve=learn,retention=retention,exams=results,mass=weights.tolist(),
                    gamma=(.08*params.gain.sigmoid()).tolist(),wall_s=perf_counter()-t0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--device',default='cuda')
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(15)
    s = Session(SEEDS[:2] if args.smoke else SEEDS,args.device,args.workers)
    runs = {m:s.run(m,args.smoke) for m in MODES}
    peak = torch.cuda.max_memory_allocated() if s.device=='cuda' else 0
    out = dict(plan=digest(PLAN.read_bytes()),meta=s.meta,runs=runs,peak=peak)
    target = DATA/'jetty_smoke.json' if args.smoke else ROOT/'analysis/results/jetty_online.json'
    target.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
