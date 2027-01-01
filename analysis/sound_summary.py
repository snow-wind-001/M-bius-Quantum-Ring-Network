"""E18 paired contrasts. Each independent student is one bootstrap unit."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analysis.sail_summary import paired
from experiments.sound_play import WORDS

BASE = Path(__file__).resolve().parent
DATA = BASE/'results'


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def read(stem: str, plan: str = '') -> dict:
    d = json.loads((DATA/f'sound_{stem}.json').read_text())
    if plan and d['plan'] != digest(BASE/f'sound_{plan}.md'):
        raise ValueError(f'Plan changed for {stem}')
    return d


def compare(rows: list, main: str, fields: tuple) -> dict:
    """Mean and 95% interval for main minus comparator on aligned participants."""
    if len(rows)!=32:
        raise ValueError('Incomplete set of paired streams')
    values = {k:{f:np.array([r[k][f] for r in rows],float) for f in fields} for k in rows[0]}
    return dict(mean={k:{f:v.mean() for f,v in s.items()} for k,s in values.items()},
                difference={k:{f:paired(values[main][f]-v) for f,v in s.items()}
                            for k,s in values.items() if k!=main})


def old_drop(old: list) -> float:
    r = np.asarray(old,float).mean(1)
    return float(r[0]-r.min())


def play() -> dict:
    data = read('play','plan')
    out = {}
    for domain in ('cyclic','irregular'):
        rows = []
        for group in data[domain].values():
            if group['queue']['trace']!=group['shared']['trace']:
                raise ValueError('Queue mismatch')
            row = {}
            for arm,x in group.items():
                stages = x['stages']
                if sum(a['buys'].count('1') for a in stages)!=x['paid'] or len(x['games'])!=40:
                    raise ValueError('Incomplete game ledger')
                times = [v for a in stages for v in a['n80']]
                row[arm] = dict(paid=x['paid'],online=sum(a['hits'].count('1') for a in stages)/1280,
                                old_drop=old_drop(x['old']),end=np.mean(x['hold'][-1]),
                                old_end=np.mean(x['old'][-1]),ms=x['ms'],score_bytes=x['score_bytes'],
                                black=np.mean([v[0]>0 for v in x['games']]),
                                sealed=x['updates'][-1][4],missed=sum(v is None for v in times),
                                n80=np.mean([17 if t is None else t for t in times]))
            rows.append(row)
        out[domain] = compare(rows,'shared',tuple(rows[0]['shared']))
    return out


def route() -> dict:
    data = read('route','route_plan')
    wakes = read('wake','wake_plan')
    out = {}
    for d in ('cyclic','irregular','mixed'):
        rows,again = [],[]
        for key,group in data[d].items():
            row = {}
            for k,x in group.items():
                row[k] = dict(paid=x['paid'],online=x['hits']/1280,old_drop=old_drop(x['old']),
                              old_end=np.mean(x['old'][-1]),correct=x['right']/8,ms=x['ms'],
                              used=x['total_use'],misuse=x['wrong_use'],frozen=x['frozen'],
                              **{t:sum(e[1]==t for e in x['events']) for t in ('activate','sleep','wake')})
            rows.append(row)
            a,b = wakes[d][key]
            if a['trace']!=group['pooled']['checksum']:
                raise ValueError('Wake baseline mismatch')
            again.append([a['wakes'],a['paid']-b['paid'],(a['hits']-b['hits'])/1280])
        out[d] = compare(rows,'pooled',tuple(rows[0]['pooled']))
        a,b,c = np.array(again).T
        out[d]['wake_vs_once'] = dict(wakes=int(a.sum()),affected=int((a>0).sum()),
                                      paid=paired(b),online=paired(c))
    return out


def confirm() -> dict:
    data = read('confirm','confirm_plan')
    if data['features']!=digest(DATA/'sound_count_check.json'):
        raise ValueError('Changed count observations')
    out = {}
    fields = ('paid','total','online','initial','first','old0','final','local','laws','exact','alerts')
    for name,cohort in data.items():
        if not isinstance(cohort,dict):
            continue
        for group in cohort.values():
            for x in group.values():
                if x['games']!=48 or sum(c for _,c in x['by_stage'])!=x['total']:
                    raise ValueError('Incomplete quantity ledger')
        out[name] = compare(list(cohort.values()),'checked',fields)
        vals = out[name]['mean']
        out[name]['reductions'] = {k:1-vals['checked'][k]/vals['table'][k] for k in ('paid','total')}
    return out


def memories() -> dict:
    source = read('play')['cyclic']
    out = {}
    for file,plan in (('lora','lora_plan'),('margin','repair_plan'),('early','repair_plan')):
        d = read(file,plan)
        if d['source']!=digest(DATA/'sound_play.json'):
            raise ValueError('Changed teaching ledger')
        for arm in (['early'] if file=='early' else ['protected','free','permuted']):
            samples = {s:r if arm=='early' else r[arm] for s,r in d['rows'].items()}
            rows = list(samples.values())
            # Unknown aliases cannot score for the learned-address metric.
            held = sum(int(p==source[s]['shared']['drafts'][1].get(WORDS[j%8],-2))
                       for s,r in samples.items() for j,p in enumerate(r['pred'][48:]))
            out[file if arm=='early' else file+'_'+arm] = dict(
                **{k:sum(r[k] for r in rows) for k in ('known','fit','dev','old_flips','pass_gate')},
                held=held,peak_anchor_gap=max(r['anchor_gap'] for r in rows),
                same_word_flips=sum(r.get('neg_flips',0) for r in rows),
                **{k:{f:np.mean([r[k][f] for r in rows]) for f in ('flips','kl')}
                   for k in ('other','check')})
    return out


def transfer() -> dict:
    rows = read('transfer','transfer_plan')['rows']
    after = read('action')['rows']
    if rows.keys()!=after.keys():
        raise ValueError('Unpaired action check')
    samples = [v['records'] for v in rows.values()]
    result = compare(samples,'margin',('new','total','count','right','outcome','start','end'))
    result['same_as_table'] = {k:sum(v[k]['trajectory']==v['table']['trajectory'] for v in samples)
                               for k in samples[0]}
    for name,trial in [('direct',[v['actions'] for v in rows.values()]),('prefix',list(after.values()))]:
        result[name] = {k:{f:sum(r[k][f] for r in trial) for f in trial[0][k]} for k in trial[0]}
    return result


def main() -> None:
    z = dict(play=play(),route=route(),confirm=confirm(),memories=memories(),transfer=transfer())
    (DATA/'sound_summary.json').write_text(json.dumps(z,allow_nan=False,indent=1)+'\n')


if __name__=='__main__':
    main()
