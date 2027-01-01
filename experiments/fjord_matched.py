"""Post-hoc matched storage comparisons. Optimistically cost uncompressed numeric arrays."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from analysis.sail_summary import paired
from experiments.fjord_interrupt import OUT as SOURCE, ROOT, DATA, SEEDS, digest, setup, sequence
from mqr.studies.fjord_memory import Learner, Diagnostic

PLAN = ROOT/'analysis/fjord_matched_plan.md'
OUT = DATA/'fjord_matched.json'


class Raw(Learner):
    """Full posterior drafts, no limit on their count. Rank by the same likelihood ratio."""
    def _old(self) -> list:
        return Diagnostic._old(self)

    def activate(self, name, key, text, raw):
        old = self.drafts
        self.drafts = {}
        if name in old:
            self.resumed += 1
            self.drafts[name] = old.pop(name)
        super().activate(name,key,text,raw)
        def size():
            return sum(len(n.encode())+8+x.nbytes+t.maps.nbytes+t.prior.nbytes+t.counts.nbytes+
                       t.null.nbytes+t.state.address.nbytes+t.state.signed.nbytes+t.state.paths.nbytes
                       for n,(x,t) in old.items())
        while size()>self.budget:
            victim = min(old,key=lambda w:old[w][1].log_ratio)
            del old[victim]
            self.evictions += 1
            self.rejected += 1
        self.peak = max(self.peak,size())
        self.peak_drafts = max(self.peak_drafts,size()+self.draft_size())
        self.drafts = old | self.drafts


def run(seed: int) -> tuple:
    arms = {'raw':Raw,'small':lambda:Learner(budget=8192),
            'early':lambda:Learner(budget=8192,priority=False)}
    args = setup(seed)
    out = {a:sequence(seed,a,*args,factory=f) for a,f in arms.items()}
    print(seed,flush=True)
    return seed,out


def measures(r: dict) -> dict:
    core = [v for v in r['lessons'] if v['phase'] in range(4) and v['role']!='noise']
    return dict(total=sum(v['paid'] for v in r['lessons'] if v['phase']<4),
                peak=r['memory']['peak'],drafts=r['memory']['peak_drafts'],
                final=r['final']['end'],lost=r['final']['lost'],
                **{k:np.mean([t[k] for t in core]) for k in
                   ('present','returned','interruption','online','end','n80','sustained')})


def main() -> None:
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = dict(pool.map(run,SEEDS))
    old = json.loads(SOURCE.read_text())['rows']
    trend = {}
    for a in ('raw','small','early','joint'):
        records = [measures(rows[s][a] if a!='joint' else old[str(s)][a]) for s in SEEDS]
        trend[a] = {k:np.array([r[k] for r in records]) for k in records[0]}
    mean = {a:{k:v.mean() for k,v in item.items()} for a,item in trend.items()}
    diff = {a+'-'+b:{k:paired(trend[a][k]-trend[b][k]) for k in trend[a]}
            for a,b in [('joint','raw'),('small','early'),('joint','small')]}
    OUT.write_text(json.dumps(dict(plan=digest(PLAN),source=digest(SOURCE),rows=rows,
                                   mean=mean,delta=diff),separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
