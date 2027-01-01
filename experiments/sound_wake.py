"""E18 post-hoc: forbid reactivation while preserving the original inference gate."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

from experiments.sound_route import SEEDS, DOMAINS, OUT, DATA, ROOT, language, Exam, play
from mqr.studies.sound_route import Routed, Selector

PLAN = ROOT/'analysis/sound_wake_plan.md'


class OneShot(Selector):
    def add(self, mod: str, root: str, delta: int) -> None:
        old = len(self.events)
        super().add(mod,root,delta)
        for name,event in self.events[old:]:
            if event=='wake':
                del self.active[name]
        self.events[old:] = [(name,event) for name,event in self.events[old:] if event!='wake']


def run(args: tuple) -> tuple:
    seed,domain,ref = args
    lang,panel = language(),Exam(seed)
    pair = []
    for repeat in (True,False):
        pupil = Routed(lang.__getitem__)
        if not repeat:
            pupil.router = OneShot('pooled')
        res = play(seed,domain,'pooled',lang,panel,student=pupil)
        if repeat and res['trace']!=ref['checksum']:
            raise ArithmeticError('Changed reference')
        pair.append(dict(trace=res['trace'],paid=res['paid'],hits=sum(s['hits'].count('1') for s in res['stages']),
                         wakes=sum(event=='wake' for _,event in pupil.router.events)))
    if not pair[0]['wakes'] and pair[0]!=pair[1]:
        raise ArithmeticError('Paths differed before a wake')
    return seed,domain,pair


if __name__=='__main__':
    records = json.loads(OUT.read_text())
    tasks = [(s,d,records[d][str(s)]['pooled']) for d in DOMAINS for s in SEEDS]
    data = {d:{} for d in DOMAINS}
    data.update(plan=sha256(PLAN.read_bytes()).hexdigest())
    with ProcessPoolExecutor(max_workers=2) as pool:
        for s,d,pair in pool.map(run,tasks):
            data[d][s] = pair
    (DATA/'sound_wake.json').write_text(json.dumps(data,indent=1)+'\n')
