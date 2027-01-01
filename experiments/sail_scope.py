"""Retire the response ring only within the finite language and mailbox domain."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from experiments.sail_loop import ROOT, SEEDS, OUT, Study, digest
from experiments.jetty_stream import QUESTIONS
from mqr.studies.sail_loop import Compact, Transfer

PLAN = ROOT/'analysis/sail_scope_plan.md'
STORE = ROOT/'.external/sail_scoped.npz'


def cases(length: int) -> tuple:
    """Canonical mailbox. Sender one is unused. Interference cells are sorted."""
    if length not in (4,64):
        raise ValueError('Unverified length')
    rows = []
    for question in range(8):
        for assignment in range(2):
            for count in range(length//2):
                x = np.zeros((length,3),dtype=int)
                x[1::2,0] = 1
                x[2:,1] = 1
                x[0,2] = assignment
                x[2:2+2*count:2,2] = 1
                rows.append((x,question))
    return np.stack([m for m,_ in rows]), np.array([q for _,q in rows])


def closed(path: Path, seed: int, text: str, mailbox: np.ndarray, sender: int) -> int:
    """Consume raw indexed events [N,3]. Restrict the archived reader to tested cases."""
    if (not isinstance(mailbox,np.ndarray) or mailbox.ndim!=2 or mailbox.shape[1]!=3
            or len(mailbox) not in (4,64) or sender not in (0,1)
            or mailbox.dtype.kind not in 'iu' or not np.isin(mailbox,[0,1]).all()
            or text not in QUESTIONS[:8]):
        raise ValueError('Unsupported command or record')
    for k in range(2):
        rows = mailbox[mailbox[:,0]==k]
        if len(rows)!=len(mailbox)//2 or (rows[:,1]==0).sum()!=1:
            raise ValueError('Outside certified mailbox')
    selected = mailbox[mailbox[:,0]==sender]
    bit = int(selected[selected[:,1]==0,2][0])
    count = int(selected[selected[:,1]==1,2].sum())
    with np.load(path,allow_pickle=False) as z:
        i = z['seeds'].tolist().index(seed)
        h = float(z['gate'][i,0])*z['value'][bit]
        h += float(z['gate'][i,1])*(count*z['value'][1]+(len(selected)-1-count)*z['value'][0])
        return int(h*z['read'][i,QUESTIONS.index(text)]>0)


def main() -> None:
    torch.manual_seed(17)
    torch.set_num_threads(1)
    s = Study(SEEDS,'cuda',2)
    s.reset()
    s.opt = Transfer(s.student,'skill')
    record = json.loads(OUT.read_text())['runs']['skill']
    for i,r in enumerate(record['rows']):
        row = s.transact('live',i)
        if any(list(row[k])!=r[k] for k in ('pick','bit','evidence')):
            raise ArithmeticError('Different adaptation trace')
        if i in (15,31,47):
            s.opt.seal()
    trial = s.consolidate(record['rows'])
    if trial!=record['retire']:
        raise ArithmeticError('Different admission')
    with np.load(ROOT/'.external/sail_compact.npz',allow_pickle=False) as z:
        compact = Compact(torch.tensor(z['gate']),torch.tensor(z['read']))
        seeds = z['seed']
    # Only two write weights, eight query projections, and two common signed values needed.
    gate = torch.exp((compact.gate @ s.text.heading[:2].cpu().T).clamp(-6,6)).numpy().astype(float)
    read = (compact.read @ s.text.query[:8].cpu().T).numpy().astype(float)
    value = s.text.value.cpu().numpy().astype(float)
    indices = [list(SEEDS).index(i) for i in seeds]
    errors = np.zeros(len(seeds),dtype=int)
    reference = {}
    with torch.no_grad():
        for length in (4,64):
            x,q = cases(length)
            signed = gate[:,0,None]*value[x[:,0,2]][None,:] + gate[:,1,None]*value[x[:,2::2,2]].sum(1)[None,:]
            predicted = signed*read[:,q]>0
            idx,m,k,question = s.inputs(np.repeat(indices,len(q)),np.tile(x,(len(seeds),1,1)),
                                        np.zeros(len(q)*len(seeds)),np.tile(q,len(seeds)))
            raw = torch.cat([s.student(s.text,idx[j],m[j],k[j],question[j],'live')[0]
                             for j in torch.arange(len(idx),device=s.device).split(256)])
            expected = raw.cpu().numpy().reshape(predicted.shape)>0
            errors += (predicted!=expected).sum(1)
            reference[length] = expected
    ok = errors==0
    np.savez(STORE,seeds=seeds[ok],read=read[ok],gate=gate[ok],value=value)
    for length in (4,64):
        x,q = cases(length)
        for i in np.flatnonzero(ok):
            for n,(m,t) in enumerate(zip(x,q)):
                if closed(STORE,int(seeds[i]),QUESTIONS[t],m,0)!=reference[length][i,n]:
                    raise ArithmeticError('Standalone replay failed')
    result = dict(plan=digest(PLAN.read_bytes()),attempted=seeds.tolist(),changes=errors.tolist(),
                  released=seeds[ok].tolist(),cases=544,paid_trace=2048,
                  archive=digest(STORE.read_bytes()),size=STORE.stat().st_size)
    (OUT.parent/'sail_scope.json').write_text(json.dumps(result,indent=2)+'\n')
    print('admitted',ok.sum(),errors.tolist())


if __name__=='__main__':
    main()
