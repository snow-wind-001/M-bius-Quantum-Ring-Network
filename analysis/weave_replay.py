"""Convert archived E9 bank-policy action receipts into validated live students."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.factor_online import ROOT, version
from mqr.studies import factor_checkpoint, weave_checkpoint
from mqr.studies.compose_student import sign
from mqr.studies.weave_language import bodies, questions
from mqr.studies.weave_named import Named, NamedLesson

OUT = ROOT/'analysis/results'


def replay(case: dict, cues: dict, tag: str, destination: Path | None = None) -> dict:
    """Use only the logged pre-feedback predictions and purchased labels to reconstruct."""
    s = case['seed']
    source = (ROOT/'.external'/f'factor_student_{s}.bin').read_bytes()
    if hashlib.sha256(source).hexdigest()!=case['root_hash']:
        raise ValueError('Different E8 prefix')
    book = factor_checkpoint.load(source,tag)
    memory = Named(book, s)
    run = next(r for r in case['results'] if r['mode']=='banks')
    for nick, row in zip(case['names'], run['lessons'], strict=True):
        trial = NamedLesson(memory)
        for i, win in enumerate(row['trace']):
            q = cues[nick][int(i==5)]
            margin, buy = trial.offer(np.array(win['pred']), q, bodies('P' if i==5 else 'T', nick))
            y = np.array(win['y'])
            if not np.array_equal(sign(margin),win['a']) or not np.array_equal(buy,y!=0):
                raise ValueError('Reconstructed student changed its action or selected rows')
            item = trial.feedback((sign(margin)[buy]==y[buy]).tolist())
            if item['y']!=win['y']:
                raise ValueError('Error decoding binary feedback')
        d = row['decision']
        for field in ('action','paid','witness','table','operation','destination','probes'):
            if d[field]!=trial.result[field]:
                raise ValueError('Different switch or release')
    blob = weave_checkpoint.dump(memory,tag)
    restored = weave_checkpoint.load(blob,tag)
    if destination is not None:
        path = destination/f'weave_banks_{s}.e9'
        if path.exists():
            if path.read_bytes()!=blob:
                raise FileExistsError('Refusing to overwrite a different live student')
        else:
            with path.open('xb') as f:
                f.write(blob)
    return dict(seed=s,digest=hashlib.sha256(blob).hexdigest(),size=len(blob),paid=restored.paid,
                registered=len(restored.aliases),banks=len(restored.banks),current=restored.current,
                steps=sum(len(x['trace']) for x in restored.log),drift=restored.check())


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--export', type=Path, help='Write only new or byte-identical students')
    args = parser.parse_args()
    src = (OUT/'weave_switch.json.gz').read_bytes()
    tag, cues = version(), questions()
    rows = [replay(case,cues,tag,args.export) for case in json.loads(gzip.decompress(src))]
    if [r['seed'] for r in rows] != list(range(9301,9333)):
        raise ValueError('Wrong cohort')
    summary = {k:sum(r[k] for r in rows) for k in ('paid','registered','steps','size')}
    print(summary)
    (OUT/'weave_replay.json').write_text(json.dumps(dict(source=hashlib.sha256(src).hexdigest(),
        version=tag, students=rows, totals=summary), indent=2,allow_nan=False)+'\n')
