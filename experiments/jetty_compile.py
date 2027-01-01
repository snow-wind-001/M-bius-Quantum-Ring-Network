"""Rebuild E15b's trained direct baseline. Compile a frozen lexical protocol locally."""
from __future__ import annotations

from itertools import permutations
import json

import numpy as np
import torch

from experiments.jetty_pair import Study, STRINGS, SEEDS, DATA, ROOT, digest
from mqr.studies.relay_feedback import Segment, STOP

WORDS = ('maple','pine','lily','lemon','plum','jade','silk','birch')
ORDER = tuple(permutations(range(8),2))
OUT = DATA/'jetty_code.npz'


class Compiler(Study):
    """Encode the new syntax after creating the same calibration as E15b."""
    @torch.no_grad()
    def novel(self, model, tokenizer) -> torch.Tensor:
        raw = [f'{WORDS[j]} {a}, {WORDS[k]} {b}.' for j,k in ORDER
               for a,b in [('blue','red'),('red','blue')]]
        part = Segment.build(model.model,tokenizer,list(STRINGS[:2])+raw,STOP)
        idx = torch.arange(len(part.x),device=model.device)
        z = part.forward(model.model,idx,torch.zeros_like(part.x))
        h = torch.nn.functional.normalize(z[2:]-z[:2].mean(0))
        return torch.nn.functional.normalize(h[::2]-h[1::2])

    def configure(self, model, tokenizer):
        super().configure(model,tokenizer)
        self.q = self.novel(model,tokenizer)


def main() -> None:
    torch.manual_seed(15)
    torch.set_num_threads(1)
    c = Compiler(SEEDS,'cuda',3)
    runs = c.run('simple')
    orig = json.loads((ROOT/'analysis/results/jetty_pair.json').read_bytes())
    baseline = orig['runs']['simple']
    for a,b in zip(baseline['rows'],runs['rows'],strict=True):
        for k in ('pick','evidence','bit','target'):
            assert a[k]==list(b[k]), k
    assert runs['exams']==baseline['exams']
    with torch.no_grad():
        beta = c.student.masses(c.text)
        w = c.student.w[:,1]
        np.savez(OUT,weights=beta.cpu().double().numpy(),directions=w.cpu().double().numpy(),
                 values=c.text.value.cpu().double().numpy(),q=c.q.cpu().double().numpy())
    print('Checked all original receipts, actions, labels and probes',digest(OUT.read_bytes()))


if __name__=='__main__':
    main()
