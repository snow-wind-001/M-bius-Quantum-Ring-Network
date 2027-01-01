"""Paired assessment of the second-query intervention, including common prefixes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from analysis import strait46_stream as main
from experiments import strait46_probe as live

OUT = main.run.env.DATA/'strait46_probe.json'


def equal_start(first: dict, second: dict, game_a: dict, game_b: dict) -> bool:
    """Can both observed second questions be compared at the identical belief?

    Same source priors are checked separately by recording a derived option matrix.
    """
    a,b = game_a['events'],game_b['events']
    fields = ('ij','act','bit','buy','points','x')
    return (np.max(np.abs(np.subtract(first['start'],second['start'])))<1.e-12
            and np.max(np.abs(np.subtract(first['options'],second['options'])))<1.e-12
            and game_a['history'][:main.run.env.TIMES[1]]==game_b['history'][:main.run.env.TIMES[1]]
            and all(a[0][key]==b[0][key] for key in fields)
            and all(a[1][key]==b[1][key] for key in ('points','x','buy')))


def factual_options(seed: int, log: dict) -> list:
    """Recover all factual priors without inspecting their second answers early."""
    student = main.run.Student('switch',direct=True)
    raw = {**main.run.old.scores(),**main.run.words.load()}
    lectures = [game for game in log['games'] if not game['review']]
    answer = []
    for game,(_,(_,key,word)) in zip(lectures,main.run.tasks(seed),strict=True):
        student.begin(key,word,np.array(raw[word]))
        item = dict(options=student.options(key),start=student.post.copy())
        for e in game['events']:
            if e['buy']:
                a,b = e['ij']
                student.update(np.subtract(e['x'][b],e['x'][a]),e['bit'])
                if len(student.cards)==1:
                    item['after'] = student.post.copy()
        np.testing.assert_allclose(student.post,log['lessons'][len(answer)]['post'],atol=1.e-10)
        student.seal()
        answer.append(item)
    return answer


def grade(seed: int, log: dict, baseline: dict, cases: tuple) -> dict:
    lessons = main.run.tasks(seed)
    path,archive,options = [],[],[]
    def watch(i,phase,student):
        if phase=='begin':
            options.append(dict(options=student.options(student.active[0]),start=student.post.copy()))
            path.append([student.post.copy()])
        elif phase=='paid':
            path[i].append(student.post.copy())
        else:
            assert phase=='end'
            archive.append(np.stack([student.recall(k) for k in range(i+1)]))
    replay = live.rollout(seed,saved=log,observe=watch)
    assert replay['worst']==log['worst']<1.e-10
    raw = {**main.run.old.scores(),**main.run.words.load()}
    for game in log['games']:
        board = main.run.env.GoBoard(10)
        for k,p in enumerate(game['history']):
            if k in range(8,49,4):
                assert main.previous.canonical(board) not in cases[-1]
            board.play(p)
        assert board.game_over and board.move_history[-2:]==[100,100]
    control = factual_options(seed,baseline)
    a,b = [[g for g in r['games'] if not g['review']] for r in (log,baseline)]
    pairs = []
    data = {k:[] for k in ('hits','paid','routes','credit','wrong')}
    old = np.zeros((27,27,120),np.uint16)
    for i,(truth,(_,_,cue)) in enumerate(lessons):
        same = equal_start(options[i],control[i],a[i],b[i])
        if same:
            np.testing.assert_allclose(path[i][1],control[i]['after'],rtol=0.,atol=1.e-12)
        chosen,other = [g[i]['events'][1] for g in (a,b)]
        changed = chosen['ij']!=other['ij']
        def point(e):
            return e['points'][e['ij'][e['act']]]
        pairs.append([same,changed,point(chosen)!=point(other)])
        post = np.asarray(path[i])
        n = len(post)-1
        assert 2<=n<=4 and n==log['lessons'][i]['paid']
        frozen = np.stack([s[i] for s in archive[i:]])
        signed = main.prior.signed(post)
        assert np.max(np.abs(frozen-signed[-1]))<1.e-10
        all_hits = main.count_cases(np.concatenate((signed,frozen)),truth,cases)
        old[i:,i] = all_hits[len(post):]
        assert np.all(old[i:,i]==all_hits[n])
        steps = np.minimum(np.arange(5),n)
        data['hits'].append(all_hits[steps].astype(np.uint16))
        data['paid'].append(n)
        data['routes'].append(np.array(log['lessons'][i]['routes'])[steps])
        data['wrong'].append(int(np.argmax(raw[cue]))!=truth[1])
        data['credit'].append(np.stack([main.prior.recognition(p,truth) for p in post])[steps])
    assert all(q[0] for q in pairs[:3])
    return dict(old=old,paired=np.asarray(pairs),**{k:np.stack(v) for k,v in data.items()})


def compare(rows: list, cases: dict, baseline: dict) -> dict:
    ledger = main.account(rows,'probe')
    games = [g for row in rows for g in row['probe']['games']]
    ledger.update(calls=sum(e['calls'] for g in games for e in g['events']),
                  moves=sum(len(g['history']) for g in games),
                  worst=max(row['probe']['worst'] for row in rows))
    assert ledger['games']==648 and ledger['actions']==5184 and ledger['review'][1]==1296
    assert ledger['paid'][1]==cases['paid'].sum()
    users,boards = main.weights()
    a,b = [main.bootstrap(x,users,boards) for x in (cases,baseline)]
    outcome = dict(estimate={},difference={},common={},ledger=ledger,draws=2500,
                   seed=main.paired.SEED,baseline='switch',failure=5)
    same,changed,action = cases['paired'].transpose(2,0,1)
    after = [v['hits'][:,:,2].sum(-1).astype(np.int64) for v in (cases,baseline)]
    delta = after[0]-after[1]
    assert np.all(delta[same&~changed]==0)
    for k,mask in main.groups().items():
        count = 18*int(mask.sum())
        current = main.estimates(a[k],count)
        current.update(main.describe(cases,mask))
        outcome['estimate'][k] = current
        diff = main.estimates(a[k]-b[k],count)
        for j,key in ((2,'second_time'),(4,'final_time')):
            measures = [v['credit'][:,mask,j,0].sum(1) for v in (cases,baseline)]
            diff[key] = main.paired.interval(users@(measures[0]-measures[1]),count)
        outcome['difference'][k] = diff
        valid = same&mask
        separate = valid&changed
        outcome['common'][k] = dict(n=int(valid.sum()),changed=int(separate.sum()),
            moves=int((valid&action).sum()),improved=int((separate&(delta>0)).sum()),
            harmed=int((separate&(delta<0)).sum()),tied=int((separate&(delta==0)).sum()))
    d = outcome['difference']
    outcome['gates'] = dict(clock=d['change']['second_time'][1]>0.,
        shift=d['change']['stable'][2]<0.,cost=d['all']['cost'][2]<=.25,
        stable=d['stable']['held'][1]>=-.05,novel=d['novel']['held'][1]>=-.05,
        intact=ledger['worst']<1.e-10)
    return outcome


def run() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait',type=int,default=0)
    end = time.monotonic()+parser.parse_args().wait
    def wait(p):
        while not p.exists():
            if time.monotonic()>end:
                raise FileNotFoundError(p)
            time.sleep(5)
    keys = live.sources()
    default = main.run.sources()
    panel = main.exam.cases()
    inputs = [Path(__file__),Path(main.__file__),Path(live.__file__),main.OUT,
              main.OUT.with_suffix('.npz'),Path('analysis/strait46_probe_plan.md')]
    values,rows = [],[]
    for seed in main.run.SEEDS:
        paths = [live.DIR/f'{seed}.json', main.run.DIR/f'{seed}_switch.json']
        inputs.extend(paths)
        for p in paths:
            wait(p)
        log = live.load(seed,keys)
        match = main.run.load(seed,'switch',default)
        values.append(grade(seed,log,match,panel))
        rows.append(dict(probe=log))
        print(seed,flush=True)
    wait(main.OUT)
    summary = json.loads(main.OUT.read_bytes())
    assert main.digest(main.OUT.with_suffix('.npz'))==summary['arrays']
    assert all(v==main.digest(Path(k)) for k,v in summary['sources'].items())
    with np.load(main.OUT.with_suffix('.npz'),allow_pickle=False) as z:
        control = {k:z['switch_'+k] for k in ('hits','paid','credit')}
    current = {k:np.stack([v[k] for v in values]) for k in values[0]}
    result = compare(rows,current,control)
    result['sources'] = {str(p):main.digest(p) for p in inputs}
    main.save(OUT,result,dict(probe=current))
    print(result['gates'])


if __name__=='__main__':
    run()
