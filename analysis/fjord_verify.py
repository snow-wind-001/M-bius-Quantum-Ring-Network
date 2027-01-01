"""Reconstruct paired costs, milestones, late return failures and decision traces."""
import json

import numpy as np

from analysis.sail_summary import paired
from experiments import (fjord_confirm, fjord_interrupt, fjord_matched, fjord_pilot,
                         fjord_branch, fjord_room, fjord_packet)
from experiments.estuary_study import DATA, digest, setup
from mqr.studies.fjord_memory import Learner

OUT = DATA/'fjord_verify.json'


def load(study) -> dict:
    data = json.loads(study.OUT.read_text())
    assert data['plan']==digest(study.PLAN)
    if 'text' in data:
        assert data['text']==digest(study.TEXT)
    if 'keys' in data:
        assert data['keys']==digest(study.KEYS)
    return data


def same(expected: list, actual: list) -> None:
    for x,y in zip(expected,actual,strict=True):
        if any(y[k]!=x[k] for k in x if k!='ms'):
            raise ArithmeticError('Reproduction mismatch')


def audit(study) -> dict:
    data = load(study)
    arms = list(dict.fromkeys(a for r in data['rows'].values() for a in r))
    totals = {a:dict(games=0,miss=0,below=0,bad_novel=0,paid=0,lost=0,absent=0,
                     steps=0,recovered=0,closed=0,drift=0.) for a in arms}
    for rows in data['rows'].values():
        for arm,result in rows.items():
            report = totals[arm]
            lessons = result['lessons']
            games = sum(len(x['margins']) for x in lessons)
            assert games==(152 if arm=='cold' else 168)
            assert games*32==result['moves']
            report['games'] += games
            report['paid'] += sum(t['paid'] for t in lessons if t['phase']<4)
            report['lost'] += result.get('final',{}).get('lost',0)
            report['steps'] += result['moves']
            report['recovered'] += result.get('memory',{}).get('resumed',0)
            report['closed'] += result.get('memory',{}).get('offers',0)
            report['drift'] = max(report['drift'],result['drift'],*result['errors'])
            assert sum(t['paid'] for t in lessons)==result['paid']==result['trial_steps']+result['updates']
            for t in lessons:
                if t['role']=='noise' or t['phase'] not in range(4):
                    continue
                scores = t['exam']
                spent = np.arange(len(scores))
                if 'first_paid' in t:
                    spent[t['first_paid']+1:] -= 1
                    report['absent'] += 1-t['present']
                    assert t['entered']==scores[t['first_paid']]
                    assert t['returned']==scores[t['first_paid']+1]
                assert spent[-1]==t['paid'] and t['paid']<=32
                good = np.array(scores)>=.8
                assert t['n80']==(spent[good][0] if good.any() else 33)
                late = np.minimum.accumulate(good[::-1])[::-1]
                assert t['sustained']==(spent[late][0] if late.any() else 33)
                assert t['miss']==int(not good.any()) and t['below']==int(not good[-1])
                report['miss'] += t['miss']
                report['below'] += t['below']
                if t['role'] in ('perm','iid'):
                    report['bad_novel'] += t['below']
    if 'summary' in data:
        for a in totals:
            assert abs(totals[a]['paid']/len(data['rows'])-data['summary']['mean'][a]['total'])<1.e-7
    return totals


def curve(study) -> list:
    pairs = []
    for group in load(study)['rows'].values():
        def cost(arm):
            return np.cumsum([sum(t['paid'] for t in group[arm]['lessons'] if t['phase']==stage)
                              for stage in range(-1,4)])
        pairs.append(cost('cold')-cost('joint'))
    return [paired(x) for x in np.array(pairs).T]


def equivalence() -> dict:
    plain,split = load(fjord_confirm),load(fjord_interrupt)
    for seed in fjord_confirm.SEEDS[:2]:
        _,record = fjord_confirm.run(seed,fifo=True)
        for arm in ('joint','prior','cold'):
            same(plain['rows'][str(seed)][arm]['lessons'],record[arm]['lessons'])
    for seed in fjord_interrupt.SEEDS[:2]:
        row = fjord_interrupt.sequence(seed,'joint',*setup(seed),factory=lambda:Learner(retire=False,fifo=True))
        same(split['rows'][str(seed)]['joint']['lessons'],row['lessons'])
    return dict(fifo=6,fifo_without_retirement=2)


def room() -> dict:
    data = load(fjord_room)
    rows = {}
    for name,v in data['rows'].items():
        seed,mode = name.split('_')
        key,r = fjord_room.run((int(seed),mode),v['events'])
        assert key==name and all(v[k]==r[k] for k in v if k!='seconds')
        groups = []
        for lo,hi in [(0,8),(8,24),(24,28)]:
            block = r['games'][lo:hi]
            groups.append(dict(paid=sum(t['paid'] for t in block),n=16*len(block),
                               correct=sum(t['hits'] for t in block),other=sum(t['shadow'] for t in block)))
        rows[name]=groups
    return rows


def main() -> None:
    assert load(fjord_matched)['source']==digest(fjord_interrupt.OUT)
    packets = load(fjord_packet)
    assert packets['small']==digest(fjord_matched.OUT) and packets['large']==digest(fjord_interrupt.OUT)
    fresh = [packets['rows'][str(i)] for i in fjord_packet.FRESH]
    assert json.loads(json.dumps(fjord_packet.compare(fresh)))==packets['fresh']
    for group in packets['rows'].values():
        assert group['compact']['memory']['peak']<=8192
    out = {k:audit(v) for k,v in [('pilot',fjord_pilot),('branch',fjord_branch),
          ('confirm',fjord_confirm),('interrupt',fjord_interrupt),('matched',fjord_matched),
          ('packet',fjord_packet)]}
    out.update(continuous=curve(fjord_confirm),interrupted=curve(fjord_interrupt),
               equivalence=equivalence(),room=room())
    OUT.write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
