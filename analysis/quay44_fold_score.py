"""Verify all 27 sealed outputs on the new blind panel, including after compaction."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from analysis import quay44_stream as base
from experiments import quay44_fold as fold

OUT = fold.env.DATA/'quay44_fold.json'


def continuation_ledger(groups: list) -> dict:
    """Account only for the nine new lessons and their three read-only reviews."""
    entries = []
    for record in groups:
        lessons = record['lessons'][18:]
        games = record['games']
        assert len(lessons) == 9 and len(games) == 12
        teaching = [g for g in games if not g['review']]
        for game, lesson in zip(teaching, lessons, strict=True):
            assert sum(e['buy'] for e in game['events']) == lesson['paid']
        entries.append({'adaptive': dict(
            games=games, peak=record['peaks'][0], end=lessons[-1]['bytes'][0],
            lessons=[{'weights': row['post']} for row in lessons])})
    costs = base.base.old.sound39_score.account(entries, 'adaptive')
    costs['mean_closing_posterior'] = costs.pop('weights')
    costs['calls'] = sum(e['calls'] for r in groups for g in r['games'] for e in g['events'])
    return costs


def validate(outcomes: list, tasks: list, cases: tuple, words: dict) -> np.ndarray:
    """Return closing scores, checking every later view and both controls by opening."""
    x,_,answers,points,_ = cases
    counts = []
    for j,(truth,(axis,_,cue)) in enumerate(tasks):
        indexes = [k*3+words[cue] if axis == 0 else 3*words[cue]+k for k in range(3)]
        source = x[indexes].reshape(3,-1).T
        correct = answers[truth[2]][fold.env.AXES.index(truth[:2])]
        weights = np.concatenate([obs[:,j,:] for obs in outcomes[j:]],axis=0)
        assert np.max(np.abs(weights-weights[0])) < fold.LIMIT
        unique,rev = np.unique(weights,axis=0,return_inverse=True)
        pred = (source@unique.T).T.reshape(-1,360,16)
        values = (base.base.old.space.picks(pred,points)==correct).reshape(-1,120,360).sum(-1)
        totals = values[rev.reshape(-1)]
        assert len(totals)==3*(len(tasks)-j) and np.all(totals==totals[0])
        counts.append(totals[0])
    return np.stack(counts)


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument('--wait',type=int,default=0)
    limit = time.monotonic()+cli.parse_args().wait
    keys,oldkeys = fold.sources(),fold.parent.sources()
    cases = base.exam()
    words = fold.env.lang.load()
    groups = []
    hits = []
    files = [Path(__file__),Path(fold.__file__),Path(base.__file__),base.spatial.ARCHIVE,
             base.spatial.OUT,Path('analysis/quay44_fold_plan.md')]
    for seed in fold.parent.SEEDS:
        path = fold.DIR/f'{seed}.json'
        while not path.exists():
            if time.monotonic()>=limit:
                raise FileNotFoundError(path)
            time.sleep(4)
        files.extend((path,fold.parent.DIR/f'{seed}_linked.json'))
        prefix = fold.parent.load(seed,'linked',oldkeys)['record']
        saved = fold.load(seed,keys)
        for game in saved['games']:
            board = fold.env.GoBoard(10)
            for t,p in enumerate(game['history']):
                if 8<=t<=48 and t%4==0:
                    assert base.previous.canonical(board) not in cases[-1]
                board.play(p)
            assert board.game_over and board.move_history[-2:]==[100,100]
        _,outputs = fold.rollout(seed,prefix,saved=saved)
        hits.append(validate(outputs,fold.lessons(seed),cases,words))
        groups.append(saved)
        print(seed,flush=True)
    costs = continuation_ledger(groups)
    assert costs['games']==216 and costs['review'][1]==432
    paid = np.array([[c['paid'] for c in r['lessons']] for r in groups])
    counts = np.stack(hits)
    assert paid[:,18:].sum()==costs['paid'][1]
    sizes = np.array([[c['bytes'] for c in r['lessons']] for r in groups])
    after = counts[:,18:].sum(-1)
    result = dict(sources={str(f):base.digest(f) for f in files}, ledger=costs,
                  shifts=[r['fold'] for r in groups], attempts=sum(r['attempts'] for r in groups),
                  switching_peak=max(r['candidate'] for r in groups),
                  resident_peaks=np.max([r['peaks'] for r in groups],axis=0).tolist(),
                  history_bytes=sizes.max(0).tolist(), matches=len(groups)*27*28//2*3*120,
                  errors={k:max(r['worst'][k] for r in groups) for k in groups[0]['worst']},
                  passed=int((after>=34560).sum()), accuracy=float(after.mean()/43200.),
                  post_fold_paid=int(paid[:,25:].sum()),post_fold_passed=int((after[:,7:]>=34560).sum()))
    base.base.old.inlet40_score.save(OUT,result,dict(archive=dict(paid=paid,counts=counts,sizes=sizes)))
    print(result['shifts'],result['errors'],result['post_fold_paid'])


if __name__=='__main__':
    main()
