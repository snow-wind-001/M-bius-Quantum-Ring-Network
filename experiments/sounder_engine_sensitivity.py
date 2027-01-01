"""Exploratory only. Raise the evidence threshold for skipping a purchase, not predicting."""
from __future__ import annotations

import json

import numpy as np

from experiments.sounder_engine_replay import (
    DATA, LIVE, OUT as FIXED, ROOT, SEEDS, Student, check, digest, encode, interval, load,
    panel, request,
)
from experiments.sounder_engine_score import BOOT, TEXTS, coefficients

PLAN = ROOT/'analysis/sounder_engine_sensitivity_plan.md'
LOCK = '1bb9b291d127659e4be4ba3aae34a08712eb959955b80b951c72c6b22c84f476'
OUT = DATA/'sounder_engine_sensitivity.json'


def simulate(s: dict, keys: dict, threshold: int, exam: np.ndarray) -> tuple:
    learner = Student('local' if threshold==0 else 'guard')
    events = [e for game in s['games']['local'] for e in game['events']]
    for index, e in enumerate(events):
        user, text, _ = request(s['roles'], s['stream'], index)
        move, buy, _, overlap, _ = learner.offer(user,text,encode(text,keys),e['vote'])
        if not buy and text not in learner.users[user].archive.tags and overlap < threshold:
            pending = list(learner.pending)
            pending[5] = buy = True
            learner.pending = tuple(pending)
        if buy:
            action, paid = e['proposals'][0][:2]
            check(paid, 'missing receipt')
            learner.settle(bool(e['correct'][0]^move^action))
        else:
            learner.settle(None)
    return learner.fee, np.stack([np.sign(learner.predict(i,exam)) for i in range(5)])


def main() -> None:
    check(digest(PLAN)==LOCK, 'sensitivity design')
    record = json.loads(LIVE.read_text())
    previous = json.loads(FIXED.read_text())
    streams = [record['streams'][str(seed)] for seed in SEEDS]
    board = panel(record)[0][:, :, 0]
    rng = np.random.default_rng(26262)
    n = len(streams)
    sw = rng.multinomial(n, np.ones(n)/n, BOOT)/n
    bw = rng.multinomial(len(board), np.ones(len(board))/len(board), BOOT)/len(board)
    keys = load()
    exam = np.stack([encode(g[k:k+2],keys) for g in TEXTS[:8] for k in range(0,8,2)])
    signs = np.array([[np.repeat(1.-2.*np.array(z['bits']),4) for z in s['roles']] for s in streams])
    kinds = np.array([[z['kind'] for z in s['roles']] for s in streams])
    results = {}
    base = None
    for threshold in (0,4,5,6):
        costs, states = zip(*(simulate(s,keys,threshold,exam) for s in streams))
        co = coefficients(np.stack(states),signs,np.ones_like(signs,bool))
        if threshold==0:
            base = co
        d = np.array(costs)-35
        row = dict(total=sum(costs), relative_price=interval(d.mean(),sw@d))
        for label, mask in [('shared',kinds=='shared'),('nonshared',kinds!='shared'),
                            ('weak',kinds=='weak'),('independent',kinds=='independent')]:
            gap = (co-base)[mask].reshape(n,-1,3).mean(1)
            row[label] = interval(gap.mean(0)@board.mean(0), ((sw@gap)*(bw@board)).sum(1))
        results[str(threshold)] = row
        if threshold==4:
            check(row['total']==previous['ledger']['guard']['total'], 'different shadow')
            for label in ('shared','nonshared'):
                expected = previous['groups'][label]['local']['guard_minus']['exam']
                check(np.max(np.abs(np.subtract(row[label],expected))) < 1.e-10, 'different score')
    OUT.write_text(json.dumps(dict(plan=LOCK,source=digest(FIXED),results=results),
                              separators=(',', ':'), allow_nan=False)+'\n')
    print(results)


if __name__=='__main__':
    main()
