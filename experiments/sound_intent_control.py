"""Secondary controls on the E18 intent panel, with identical semantic observations."""
from __future__ import annotations

import json

import numpy as np
import torch

from analysis.sail_summary import paired
from experiments.sound_intent import Intent, ROOT, SEEDS, OUT as PRIOR, digest
from mqr.studies.sail_loop import Transfer
from mqr.studies.sound_loop import Gated

OUT = ROOT/'analysis/results/sound_intent_control.json'


class Control(Intent):
    def run_control(self, mode: str) -> dict:
        self.variant = 1
        self.centered = self.text = self.heads[0][1]
        self.student = Gated(list(self.seeds),self.text.heading.size(1),True).to(self.device)
        self.opt = Transfer(self.student,mode if mode in ('plain','random') else 'skill')
        branch = 'even' if mode=='even' else 'live'
        rows = []
        for i in range(64):
            row = self.transact(branch,i)
            self.student.settle(self.inputs(row['evidence'])[0])
            if i in (15,31,47):
                self.opt.seal()
            rows.append({k:row[k] for k in ('pick','bit','evidence','step','hits')})
        return dict(training=rows,**self.assess(branch))


def main() -> None:
    torch.manual_seed(17)
    torch.set_num_threads(1)
    s = Control(SEEDS,'cuda',2)
    prior = json.loads(PRIOR.read_text())
    if json.loads(json.dumps(s.details))!=prior['terms']:
        raise ArithmeticError('Different semantic inputs')
    runs,means,delta = {},{},{}
    for mode in ('skill','plain','random','even'):
        runs[mode] = s.run_control(mode)
        if mode=='skill' and json.loads(json.dumps(runs[mode]))!=prior['runs']['intent']:
            raise ArithmeticError('Mismatched online run')
        print(mode,np.mean(runs[mode]['new']['pairs']),flush=True)
    for k in ('previous','new'):
        fields = ('all','former','latter','route','pairs')
        means[k] = {a:{f:np.mean(r[k][f]) for f in fields} for a,r in runs.items()}
        delta[k] = {a:{f:paired(np.subtract(runs['skill'][k][f],r[k][f])) for f in fields}
                    for a,r in runs.items() if a!='skill'}
    out = dict(source=digest(PRIOR.read_bytes()),means=means,skill_minus=delta,runs=runs)
    OUT.write_text(json.dumps(out,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
