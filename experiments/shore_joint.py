"""Joint evaluation of interpretation updates with dense and reconstructible priors."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from analysis.sail_summary import paired
from experiments.shore_words import DATA, ROOT, TEXT, Check, Dialogue, digest, exam, school, stage
from mqr.studies.shore_dialogue import FullDialogue, CompactDialogue

PLAN = ROOT/'analysis/shore_joint_plan.md'
OUT = DATA/'shore_joint.json'
SEEDS = range(19701,19733)
DOMAINS = ('compose','fresh')


def run(seed: int) -> tuple:
    check = Check(seed,json.loads(TEXT.read_text()))
    results = {}
    for d in DOMAINS:
        words,maps,_ = school(seed,d)
        arms = {}
        for mode,cls in [('baseline',Dialogue),('dense',FullDialogue),('sleep',CompactDialogue)]:
            p = cls()
            lessons = [stage(p,check,words,maps,seed,i,early=False) for i in range(9)]
            if p.paid!=sum(p.votes.values())+sum(x.receipts.sum() for x in p.book.values()):
                raise ArithmeticError('Charges differ')
            arms[mode] = dict(paid=p.paid,online=sum(v['hits'] for v in lessons[-4:])/512,
                              end=np.mean(exam(p,check,words[4:],maps[4:])),
                              old=np.mean(exam(p,check,words[2:4],maps[2:4])),
                              opinion=sum(p.votes.values()),size=sum(p.payload().values()),
                              traces=[t['trajectory'] for t in lessons])
        if any(v!=arms['dense'][k] for k,v in arms['sleep'].items() if k!='size'):
            raise ArithmeticError('Altered trajectory')
        results[d] = arms
    return seed,results


def main() -> None:
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = dict(pool.map(run,SEEDS))
    summary = {}
    for d in DOMAINS:
        fields = ('paid','online','end','old','opinion','size')
        means = {a:{k:np.mean([x[d][a][k] for x in rows.values()]) for k in fields}
                 for a in ('baseline','dense','sleep')}
        diffs = {k:paired([x[d]['sleep'][k]-x[d]['baseline'][k] for x in rows.values()]) for k in fields}
        summary[d] = dict(mean=means,difference=diffs)
    OUT.write_text(json.dumps(dict(plan=digest(PLAN),text=digest(TEXT),summary=summary,rows=rows),
                              allow_nan=False,separators=(',',':'))+'\n')
    print(json.dumps(summary))


if __name__=='__main__':
    main()
