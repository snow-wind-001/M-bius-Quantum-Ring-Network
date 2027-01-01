"""Separate pilot contamination, physical cost and conditional transfer checks for E33."""
from __future__ import annotations

import json

import numpy as np

from experiments import prism_engine as sim
from experiments import prism_engine_score as metrics
from experiments.arc_engine_log_score import boards
from experiments.dune_engine import AT, DATA, digest, require
from experiments.reef_engine_dev import save

OUT = DATA/'prism_engine_audit.json'


def physical(raw: dict) -> dict:
    counts = dict(paid=0,skipped=0,audit=0,games=0,exam=0)
    seen = set()
    for student in raw['streams'].values():
        for seq in student['paths'].values():
            for game in seq:
                counts['games'] += 1
                require(game['history'][-2:]==[100,100],'unfinished game')
                seen.update(boards(game['history'],AT))
                for k,event in enumerate(game['events']):
                    require(event['buy']==sim.purchase(game['j'],k),'wrong paid position')
                    if event['ranks'] is None:
                        counts['skipped'] += 1
                        require(not game['review'] and not event['buy'] and event['step']==0.,
                                'skip changed model')
                    else:
                        require(len(event['ranks'])==16,'feedback exposure')
                        require(event['buy']!=game['review'],'source of label')
                        counts['paid' if event['buy'] else 'audit'] += 1
    held = set()
    for group in raw['tests'].values():
        for case in group:
            counts['exam'] += 1
            require(np.shape(case['ranks'])==(3,16),'exam shape')
            held.update(boards(case['history'],(len(case['history']),)))
    require(len(held)==840 and not held & seen,'exam duplicates')
    counts['calls'] = counts['paid']+counts['audit']+counts['exam']
    counts['bits'] = counts['paid']*64
    return dict(ledger=counts,live=seen,held=held)


def recount(trials: list) -> dict:
    entries = [r for student in trials for r in student[1:]]
    for r in entries:
        c = r['curve']
        first = next((i for i,s in enumerate(c) if s>=.80),25)
        stable = next((i for i in range(25) if min(c[i:])>=.80),25)
        require((first,stable)==(r['first'],r['stable']),'threshold')
    return dict(zero=sum(r['first']==0 for r in entries),
                ever=sum(r['first']<25 for r in entries),stable=sum(r['stable']<25 for r in entries),
                always=sum(r['stable']==0 for r in entries),
                acquired=sum(0<r['first'] and r['stable']<25 for r in entries),
                failed=sum(r['first']==25 for r in entries))


def transfer(main: list, comparator: list) -> dict:
    report = {}
    for metric in ('first','stable'):
        x,y = [np.array([r[metric] for student in rows for r in student[1:]])
               for rows in (main,comparator)]
        ok = (x<25)&(y>0)&(y<25)
        report[metric] = dict(valid=int(ok.sum()),both_failed=int(((x==25)&(y==25)).sum()),
                              bridge_only=int(((x<25)&(y==25)).sum()),
                              other_only=int(((x==25)&(y<25)).sum()),
                              relative=float((1.-x[ok]/y[ok]).mean()) if ok.any() else None)
    return report


def main() -> None:
    pilot = DATA/'prism_engine_pilot_games.json'
    old = physical(json.loads(pilot.read_text()))
    new = physical(json.loads(sim.OUT.read_text()))
    score = json.loads(metrics.OUT.read_text())
    old_score = json.loads((DATA/'prism_engine_pilot.json').read_text())
    require(digest(pilot)==old_score['raw'] and digest(sim.OUT)==score['raw'],'archive')
    require(not (old['live']|old['held']) & (new['held']|new['live']),'pilot reused')
    require(old['ledger']==new['ledger'],'different paid budget')
    trials = score['trials']
    result = dict(pilot=digest(pilot),raw=digest(sim.OUT),score=digest(metrics.OUT),
                  ledger=new['ledger'],pilot_ledger=old['ledger'],overlap=0,
                  counts={k:recount(v) for k,v in trials.items()},
                  transfer={k:transfer(trials['bridge'],v) for k,v in trials.items() if k!='bridge'})
    save(OUT,result)
    print(result['ledger'],result['counts'],result['transfer']['cold'])


if __name__=='__main__':
    main()
