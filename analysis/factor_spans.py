"""Verify charges and regrade stored held-out answers, including reversed statements."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from statistics import fmean

import numpy as np

if __package__:
    from .factor_summary import read, package, OUT, metric, estimate
    from .factor_pair_audit import receipts
else:
    from factor_summary import read, package, OUT, metric, estimate
    from factor_pair_audit import receipts


def bits(rows: list) -> list:
    return [(int(a >= 50),int(b >= 50),int(a % 10 >= 5),int(b % 10 >= 5)) for a,b,_,_ in rows]


def regrade(table: list, spec: tuple, entry: dict) -> None:
    x = np.asarray(table)
    cell = 2*x[:,spec[0]]+x[:,spec[1]]
    truth = (spec[2] >> cell) & 1
    predicted = np.unpackbits(np.frombuffer(bytes.fromhex(entry['actions']),dtype=np.uint8))
    hits = predicted == truth
    ba = .5*sum(hits[truth == i].mean() for i in (0,1))
    cells = [int(hits[cell == k].sum()) for k in range(4)]
    if (cells != entry['cells'] or abs(ba-entry['ba']) > 1e-10 or
            (ba >= .9 and min(cells) >= 26) != entry['pass90']):
        raise ValueError('Exam mismatch')


def summarize(rows: list) -> dict:
    counts = Counter()
    groups = {}
    stats = {}
    for si,row in enumerate(rows):
        seed = row['seed']
        if seed != 8401+si:
            raise ValueError('Wrong seed')
        idx = tuple(row['results'][0]['sealed'][0]['task'][:2])
        groups.setdefault(str(idx), []).append(si)
        process, final = map(bits,row['actions'])
        for r in row['results']:
            scores = metric(r)
            seq = r['lessons']
            tests = r['sealed']
            if (len(seq) != 20 or len(tests) != 4
                    or any(tuple(t['task'][:2]) == idx for t in seq)
                    or any(tuple(t['task'][:2]) != idx for t in tests)
                    or len(set(tuple(t['task']) for t in seq+tests)) != 24):
                raise ValueError('Held pair incorrectly allocated')
            for i,lesson in enumerate(seq):
                receipts(lesson,[bits(t) for t in row['prefixes'][i]],seed,i,counts)
                accepted = lesson['decision']['action'] in ('add','bind')
                if accepted and any(a['actions'] != lesson['release'][0]['actions'] for a in lesson['track']):
                    raise ValueError('Old approved actions changed')
                for entry in lesson['curve']+lesson['track']+lesson['release']:
                    regrade(process, lesson['task'], entry)
                    counts['regraded'] += 1
            for entry in seq+tests:
                if len(entry['end']) != 7:
                    raise ValueError('Missing reverse wording')
                for z in entry['end']:
                    regrade(final,entry['task'],z)
                    counts['regraded'] += 1
            for name, bucket in [('known',seq), ('new',tests)]:
                for label, ids in [('normal',(0,1)), ('reverse',(5,6)),
                                   ('joint',(0,1,5,6)), ('novel',(2,3,4))]:
                    scores[name+'_'+label] = fmean(t['end'][j]['ba'] for t in bucket for j in ids)
                scores[name+'_all_pass'] = fmean(all(t['end'][j]['pass90'] for j in (0,1,5,6))
                                                  for t in bucket)
            stats.setdefault(r['mode'], []).append(scores)
    if len(groups) != 6 or any(len(x) != 4 for x in groups.values()):
        raise ValueError('Wrong stratification')
    raw = {a:{k:np.array([r[k] for r in panel]) for k in panel[0]} for a,panel in stats.items()}
    rng = np.random.default_rng(8451)
    ids = np.hstack([rng.choice(group,(10000,len(group))) for group in groups.values()])
    paired = {a:{k:estimate(raw['ordered'][k]-v, ids) for k,v in record.items()}
              for a,record in raw.items() if a != 'ordered'}
    detail = {p:{a:float(rec['new_joint'][inds].mean()) for a,rec in raw.items()}
              for p,inds in groups.items()}
    means = {a:{k:float(x.mean()) for k,x in rec.items()} for a,rec in raw.items()}
    return dict(seeds=[s['seed'] for s in rows], means=means, detail=detail,
                max_ridge_error=max(max(v['ridge_error']) for v in raw.values()),
                ordered_minus=paired, checks=counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true', help='Regrade only the archived logs')
    dest = OUT/'factor_spans.json'
    if parser.parse_args().verify:
        archive = (OUT/'factor_spans.json.gz').read_bytes()
        report = summarize(json.loads(gzip.decompress(archive)))
        report['sha256'] = hashlib.sha256(archive).hexdigest()
        if report != json.loads(dest.read_text()):
            raise ValueError('Disagreement with published summary')
    else:
        rows = read('spans', list(range(8401,8425)))
        report = summarize(rows)
        report['sha256'] = package(rows, 'spans')
        dest.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    fields = 'new_joint new_normal new_reverse new_novel endT held paid wait'.split()
    print('arm',*fields)
    for a, r in report['means'].items():
        print(a, *(round(r[k],4) for k in fields))
    for a, r in report['ordered_minus'].items():
        print(a, 'new joint', r['new_joint'])
