"""Recompute E38 prices, file and memory ledgers from sealed rows and public E37 cards."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analysis import estuary38_store_replay as r
from analysis import estuary38_store_trial as t
from mqr.studies.estuary38_store import BLOCK_BYTES, D, MIN_SAVING, check


def audit() -> dict:
    run = json.loads(r.OUT.read_bytes())
    trial = json.loads(t.OUT.read_bytes())
    development = json.loads(r.OUT.with_name('estuary38_store_development.json').read_bytes())
    old_digest = sha256(json.dumps(run['rows'],sort_keys=True).encode()).hexdigest()
    check(run['inputs']==r.manifest() and old_digest==development['primary_sha256'],'Version mismatch')
    check(trial['inputs']==dict(trial=r.digest(Path(t.__file__)),main=r.digest(r.OUT),
          plan=r.digest(r.ROOT/'analysis/estuary38_store_trial_plan.md'),cli=t.cli.contract()),
          'Supplement changed')
    times = json.loads(r.TIMES.read_bytes())
    check(times['source']==r.digest(r.OUT),'Wrong timing input')
    for k,v in times['ns'].items():
        check(times['us'][k]==[len(v),*np.percentile(np.asarray(v)/1000,[50,95]).tolist()],
              'Incorrect timing summary')

    sources = {s:r.teaching(s) for s in r.ENV.SEEDS}
    table = {}
    for mode,rows in run['rows'].items():
        check(r.summary(rows)==run['summary'][mode],'Aggregate mismatch')
        saved = []
        elements,changed,nonzero_rejected = 0,0,0
        for seed,student,alloc in zip(r.ENV.SEEDS,rows,trial['shadow'][mode],strict=True):
            check(student['seed']==alloc['seed']==seed,'Misaligned student')
            check(student['restored']==9 and student['reviews']==24 and student['offers']==108
                  and student['actions']==240,'Missing classroom events')
            original = sources[seed][mode]
            taught = [g for g in original['games'] if not g['review']]
            ordered = [e for g in taught[18:] for e in g['events'] if e['buy']]
            check(student['paid']==original['updates'] and student['norms']==sum(original['counts']),
                  'Wrong teaching totals')
            page, = student['packed']
            count = 6+sum(original['counts'][:6])
            check(count==page['rows'] and page['candidate_lengths'][0]==42+count*D*8,
                  'Missing continuous values')
            elements += count*D
            changed += student['float32_changes']
            gain = BLOCK_BYTES-min(page['candidate_lengths'])
            ok = int(gain>=MIN_SAVING)
            check(student['retired']==ok and student['wake']==24*ok and
                  student['after']==len(ordered)*ok,'Wrong gate')
            if not ok:
                nonzero_rejected += sum(e['change'][0]>0 for e in ordered)
            saved.append(gain*ok)
            for i,(normal,cold,state) in enumerate(student['costs']):
                check(normal==8*D*(D+1)+(1+(i>=6))*BLOCK_BYTES,'Wrong raw payload')
                check(cold==normal-(gain*ok if i>=5 else 0) and 0<state,'Wrong retired payload')
            check(student['max_margin_drift']<1.e-8,'Unsafe drift')
        rows = trial['shadow'][mode]
        peaks = {k:max(x[k] for x in rows) for k in (
            'reference_extra','candidate_extra','encode_extra','decode_extra')}
        table[mode] = dict(max_traced=peaks, saved_bytes=sum(saved), changed=changed,
                           elements=elements, rejected_nonzero=nonzero_rejected)
    for idx,actor in enumerate(trial['actors']):
        mode = actor['policy']
        ref = run['rows'][mode][0]
        check(actor['seed']==ref['seed'] and actor['actions']==216 and actor['reviews']==24
              and actor['paid']==actor['requests']==ref['paid'],'Missing live event')
        check(actor['commands']==1+18+240+2*actor['paid'],'Wrong number of commands')
        check(actor['close']==ref['packed'][0]['reason'],'Different retirement')
        check(actor['archived_reviews']==16*ref['retired'],'Wrong review provenance')
        check(max(actor['traced'].values())<min(development['measure'][idx].values()),
              'Check read allocation correction')
    return table


if __name__ == '__main__':
    print(json.dumps(audit(),indent=1))
