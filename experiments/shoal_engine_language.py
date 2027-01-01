"""E25. Independent bilingual phrasings with the same students and paid signals."""
from __future__ import annotations

import json

import numpy as np

from experiments.shoal_engine_score import (
    DATA, LIVE, NAMES, OUT as PRIMARY, ROOT, SEEDS, aggregate, check, digest, exams, load, trace,
)
from mqr.studies.shoal_loop import TABLE, TEXTS, load as extra

PLAN = ROOT/'analysis/shoal_engine_language_plan.md'
LOCK = 'b550e8a4967525baa146574dac9c7f5c28c1815b49658b22ce64c39d2fdccb9f'
DATA_LOCK = '88bf2cbfebea84b60168381cca53317854ae99d5b8f4f685bd03fa67e4e52ff3'
OUT = DATA/'shoal_engine_language.json'


def main() -> None:
    check(digest(PLAN) == LOCK and digest(TABLE) == DATA_LOCK, 'language plan')
    current, new = load(), extra()
    check(not (current.keys() & new.keys()), 'previously observed phrases')
    unseen = tuple(words[k:k+2] for words in TEXTS[:8] for k in range(0, 8, 2))
    keys = current | new
    data, core = json.loads(LIVE.read_text()), json.loads(PRIMARY.read_text())
    check(digest(LIVE) == core['parent'] and len(unseen) == 32, 'different episodes')
    streams = [data['streams'][str(s)] for s in SEEDS]
    panel, _ = exams(data)
    traces = {}
    for name in NAMES:
        rows = [trace(s, name, keys, unseen) for s in streams]
        traces[name] = {k:np.stack([s[k] for s in rows]) for k in rows[0]}
        bank = traces[name]
        total = bank['warm']+bank['cost'].sum((1, 2, 3))
        check(total.tolist() == core['ledger'][name]['per_student'], 'cost mismatch')
    result, _ = aggregate(streams, traces, panel)
    record = dict(source=digest(PRIMARY), keys=DATA_LOCK, plan=LOCK, scores=result, messages=64)
    OUT.write_text(json.dumps(record, separators=(',', ':'), allow_nan=False)+'\n')
    for name, values in result['structured'].items():
        print(name, values['hit'], values['n80'], values['values']['exam'])


if __name__ == '__main__':
    main()
