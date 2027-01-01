"""Blind combination replication. No counts, schedules or latent answers pass into the policy."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import random

import numpy as np

from experiments.sound_novel import Quantitative, DOMAINS, run, course, DATA, Exam, language, Trial
from experiments.sound_count_check import PLAIN, PRESSURE, OUT as COUNT, PLAN
from mqr.studies.sound_agent import Navigator, ballots

SEEDS = range(18501,18533)
MODES = ('checked','table','old','manual','quiet')
OUT = DATA/'sound_confirm.json'


def permute(seed: int, domain: str, phrases: tuple) -> tuple:
    batches,order,law = course(seed,'affine')
    addr = {t.key[1]:t.lag for t in batches[0]}
    rng = random.Random(seed+18231000)
    terms = rng.sample(range(8),8)
    for j,x in enumerate(terms):
        noise = rng.randrange(8)
        shift = (law[0]*x+law[1])%8 if domain=='affine' or (domain=='break' and j<4) else noise
        batches[2+j] = [Trial((t.key[0],t.key[1],phrases[x]),(addr[t.key[1]]+shift)%8,t.sign)
                        for t in batches[2+j]]
    trained = batches[3][0]
    word = trained.key[2]
    offset = (trained.lag-addr[trained.key[1]])%8
    batches[11] = [Trial((t.key[0],t.key[1],word),(addr[t.key[1]]+offset)%8,t.sign) for t in batches[11]]
    return batches,order,law


class Check(Quantitative):
    """Check an inferred shift with receipts from different addresses before relying on it."""
    def __init__(self, semantic, features: dict, kind: str):
        super().__init__(semantic,'table_stop' if kind=='table' else 'hint' if kind=='quiet' else 'oracle',features)
        self.disabled,self.support,self.anticipated = set(),{},{}
        self.expected = None

    def components(self,item: tuple) -> tuple:
        if item[2] in self.disabled:
            return Navigator.components(self,item)
        return super().components(item)

    def offer(self, text: str, root: str, mod: str, pair: tuple):
        decision = super().offer(text,root,mod,pair)
        self.expected = None
        if (decision.buy and mod in self.features and mod not in self.disabled
                and mod not in self.confirmed and self.formula and text in self.polarity
                and root in self.address and mod not in self.shifts):
            a,b = self.formula
            proposed = (a*self.features[mod]+b)%8
            if proposed==self.anticipated.setdefault(mod,proposed):
                table = ballots(self.pending[1],8).reshape(8,2)
                options = table[(np.arange(8)+self.address[root])%8,self.polarity[text]]
                self.expected = mod,proposed,options
        return decision

    def settle(self, correct: bool | None) -> str:
        if self.pending is None:
            raise ValueError('No action')
        chosen = self.pending[2]
        event = super().settle(correct)
        if self.expected is not None:
            mod,proposed,x = self.expected
            totals = self.support.setdefault(mod,np.zeros(8,dtype=int))
            totals += x==(chosen^int(not correct))
            if totals.max()-totals[proposed]>=2:
                self.disabled.add(mod)
            self.expected = None
        return event


def trial(args: tuple) -> tuple:
    seed,style,domain = args
    lang,panel = language(),Exam(seed)
    phrases = PLAIN if style=='plain' else PRESSURE
    plan = permute(seed,domain,phrases)
    extracted = json.loads(COUNT.read_text())['values']
    rows = {}
    for mode in MODES:
        features = dict(zip(phrases,range(8))) if mode=='manual' else extracted
        if mode=='old':
            pupil = Quantitative(lang.__getitem__,'oracle',features)
        else:
            pupil = Check(lang.__getitem__,features,mode)
        row = run(seed,domain,'oracle',features,lang,panel,pupil,schedule=plan)
        part = row['stages'][6:10]
        rows[mode] = dict(paid=sum(v['cost'] for v in part),total=row['paid'],
                          online=sum(v['hits'] for v in part)/512,
                          initial=float(np.mean(row['joint_entry'])),first=part[0]['hits']/128,
                          old0=row['old'][5],final=row['old'][-1],games=len(row['games']),
                          local=sum(v['sealed'] for v in part)/32,laws=int(row['formula_at_entry'] is not None),
                          exact=int(row['law_match'] is True),alerts=len(getattr(pupil,'disabled',[])),
                          by_stage=[[v['hits'],v['cost']] for v in row['stages']],trace=row['trace'])
    return seed,style+'_'+domain,rows


def experiment() -> dict:
    out = dict(plan=sha256(PLAN.read_bytes()).hexdigest(),features=sha256(COUNT.read_bytes()).hexdigest())
    tasks = [(s,t,d) for t in ('plain','pressure') for d in DOMAINS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for s,k,v in pool.map(trial,tasks):
            out.setdefault(k,{})[str(s)] = v
            if s==SEEDS[-1]:
                print(k,flush=True)
    return out


if __name__=='__main__':
    OUT.write_text(json.dumps(experiment(),allow_nan=False,separators=(',',':'))+'\n')
