"""Assess the sequential controller on the same independent panel as E39B."""
from __future__ import annotations

import json

import numpy as np

from analysis import sound39_life_score as older
from experiments import sound39_stream as stream

OUT = stream.env.DATA/'sound39_stream_score.json'
NPZ = OUT.with_suffix('.npz')


def main() -> None:
    exam = older.build_exam(older.panel.load())
    keys = stream.inputs()
    original = json.loads(older.OUT.read_bytes())
    assert original['exam']==older.ref.digest(older.panel.BANK)
    data,files,groups = [],{},{k:[] for k in stream.POLICIES}
    for seed in stream.run.SEEDS:
        path = stream.DIR/f'{seed}.json'
        d = json.loads(path.read_bytes())
        assert d['inputs']==keys and d['seed']==seed
        files[str(seed)] = older.ref.digest(path)
        tasks,lang,prompts = stream.schedule(seed)
        parent = older.life.DIR/f'{seed}.json'
        assert original['files'][str(seed)]==older.ref.digest(parent)
        prefix = json.loads(parent.read_bytes())['arms']['plain']['initial']
        data.append(d)
        for arm in stream.POLICIES:
            record = d['arms'][arm]
            assert record['initial']==prefix and record['prompts']==prompts
            for g in record['games']:
                older.verify_game(g,exam)
            groups[arm].append(older.examine(record,tasks,lang,exam))
    arrays = {m:{k:np.stack([a[k] for a in rows]) for k in rows[0]} for m,rows in groups.items()}
    assert original['arrays']==older.ref.digest(older.NPZ)
    with np.load(older.NPZ,allow_pickle=False) as z:
        for name,source in [('solo','solo'),('plain','plain'),('monitored','grow')]:
            arrays[name] = {k:z[f'{source}_{k}'] for k in arrays['grow']}
    res = older.inference(arrays)
    res.update(files=files,exam=original['exam'],parent=older.ref.digest(older.OUT))
    res['ledger'] = {m:older.ledger(data,m,arrays[m]) for m in stream.POLICIES}
    whole = {f'{m}_{k}':a for m,r in arrays.items() for k,a in r.items()}
    if NPZ.exists():
        with np.load(NPZ,allow_pickle=False) as z:
            for k,v in whole.items():
                np.testing.assert_array_equal(z[k],v)
    else:
        with NPZ.open('xb') as f:
            np.savez_compressed(f,**whole)
    res['arrays'] = older.ref.digest(NPZ)
    if OUT.exists():
        assert json.loads(OUT.read_bytes())==res
    else:
        with OUT.open('x') as f:
            json.dump(res,f,indent=1,allow_nan=False)
    print(res['gates'])


if __name__=='__main__':
    main()
