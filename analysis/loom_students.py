"""Post hoc counts for E32. Paired people, transition windows and per-person net savings."""
from __future__ import annotations

import json
import numpy as np

from analysis.loom_score import interval
from mqr.studies.tidal_words import OUT


def summary(prefix: str, primary: str, path: str) -> dict:
    p = OUT/f'loom_{prefix}score.npz'
    results = {}
    raw = json.loads((OUT/f'loom_{path}.json').read_bytes())
    with np.load(p, allow_pickle=False) as f:
        for w in raw['people'][0]:
            def get(k, name=primary):
                return f[f'{w}_{name}_{k}']
            def diff(k):
                return get(k)-get(k,'reset')
            save = diff('fee').sum(1)<0
            joint = save & (diff('online').mean(1)>=0) & (diff('final').mean(1)>=0)
            allpass = (get('final')>=.8).all(1)
            people = dict(saved=int(save.sum()), joint=int(joint.sum()), allpass=int(allpass.sum()),
                          joint_all=int((allpass & joint).sum()),
                          cold_all=int((get('final','reset')>=.8).all(1).sum()),
                          slower=int((diff('n')>0).sum()), faster=int((diff('n')<0).sum()),
                          worse=int((diff('final')<0).sum()),
                          zero=int((get('n')==0).sum()), cold_zero=int((get('n','reset')==0).sum()),
                          paid=int(get('fee').sum()), tiny_steps=0)
            updates = np.array([event[6] for row in raw['people'] for lesson in row[w][primary]['lessons']
                                for game in lesson['rounds'] for event in game['steps'] if event[4]])
            assert len(updates)==people['paid']
            people.update(tiny_steps=int((updates==0.).sum()), mean_update=updates.mean())
            results[w] = dict(people=people)
            if prefix != 'switch_':
                continue
            # One repeated key follows each six new courses. Omit repeated keys.
            gate = np.array([[v['gate'][0] for i,v in enumerate(t[w][primary]['lessons']) if i%7!=6]
                             for t in raw['people']])
            saves = []
            for i,j in ((0,12),(12,15),(15,24),(24,27),(27,36),(24,36)):
                data = {name:interval(diff(name)[:,i:j].mean(1)) for name in
                        ('fee','n','stable','online','final')}
                saves.append(dict(first=i+1,last=j,gate=interval(gate[:,i:j].mean(1)),delta=data))
            results[w]['phases'] = saves
    return results


def main() -> None:
    result = {k:summary(*row) for k,row in zip('ABC',(
        ('','transfer','study'),('balance_','mix','balance'),('switch_','share','switch')))}
    path = OUT/'loom_students.json'
    if path.exists():
        assert json.loads(path.read_bytes()) == result
    else:
        path.write_text(json.dumps(result, allow_nan=False)+'\n')
    for batch,groups in result.items():
        for w,d in groups.items():
            print(batch,w,d['people'])
            if w=='interrupted':
                for line in d['phases']:
                    print(line['first'],line['last'],round(line['gate'][0],3),{k:np.round(v,4).tolist()
                          for k,v in line['delta'].items()})


if __name__ == '__main__':
    main()
