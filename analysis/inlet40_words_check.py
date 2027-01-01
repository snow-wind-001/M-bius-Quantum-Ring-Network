"""Independent exact suffix bounds and simultaneous answer accounting for E40 words."""
from __future__ import annotations

from collections import Counter,defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from experiments.inlet40_words_data import ROUTES, REPORT, RESULTS, digest, panel
from experiments.inlet40_words_encode import load
from mqr.studies.inlet40_words import predict, turns, views

OUT = RESULTS/'inlet40_words_check.json'


def audit() -> dict:
    record = json.loads(ROUTES.read_bytes())
    report = json.loads(REPORT.read_bytes())
    words = panel()
    if record['phrases']!=words:
        raise ValueError('Changed utterances')
    scores = load()
    weight = np.array(record['weight'])
    count = len(record['types'])
    gold = { (k,j):divmod(k,3) for k in range(9) for j in range(count) }
    text = { (k,j):turns(words[k][j]) for k,j in gold }
    predicted = {m:{k:tuple(raw[k[0]][k[1]]) for k in gold} for m,raw in record['routes'].items()}
    for (k,j),target in gold.items():
        word = words[k][j]
        if predict(word,scores,weight)!=predicted['online'][k,j]:
            raise ValueError('Runtime query mismatch')
        if tuple(np.argmax(scores[word],-1))!=predicted['qwen'][k,j]:
            raise ValueError('Incorrect full-prompt control')
        for a,b in zip(views(word,scores),views(word,scores,direct=True),strict=True):
            np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-9)
    ceilings = {}
    matched = defaultdict(list)
    for length in range(1,10):
        buckets = defaultdict(list)
        for key,v in text.items():
            buckets[tuple(v[-length:])].append(key)
        bound = sum(max(Counter(gold[k] for k in group).values()) for group in buckets.values())
        ceilings[length] = dict(ceiling=bound,contexts=len(buckets))
        for i in range(2):
            pairs = [(a,b) for group in buckets.values() for a,b in combinations(group,2)
                     if a[1]==b[1] and gold[a][i]!=gold[b][i] and gold[a][1-i]==gold[b][1-i]]
            if pairs and length in (1,7,8):
                matched[f'{length}_{i}'] = pairs
    stats = {}
    for mode,preds in predicted.items():
        correct = {k:gold[k]==preds[k] for k in gold}
        total = sum(correct.values())
        if total!=report['summary']['routes'][mode]['joint']:
            raise ValueError('Changed semantic count')
        pairs = {}
        for key,indices in matched.items():
            i = int(key[-1])
            pairs[key] = dict(total=len(indices),both=sum(correct[a] and correct[b] for a,b in indices),
                              reacts=sum(preds[a][i]!=preds[b][i] for a,b in indices),
                              flips_other=sum(preds[a][1-i]!=preds[b][1-i] for a,b in indices))
        stats[mode] = dict(correct=total,pairs=pairs)
    board = json.loads((RESULTS/'inlet40_words_board.json').read_bytes())
    for mode,entry in board['online_minus'].items():
        if (entry['changed']!=entry['repaired']+entry['harmed']
                or entry['net']!=entry['repaired']-entry['harmed']
                or entry['net']!=board['methods']['online']['hits']-board['methods'][mode]['hits']):
            raise ValueError('Inconsistent downstream count')
    return dict(ceiling=ceilings,methods=stats,observations=len(gold),
                route_file=digest(ROUTES),scores=digest(REPORT),code=digest(Path(__file__)))


if __name__=='__main__':
    report = json.loads(json.dumps(audit()))
    if OUT.exists():
        if json.loads(OUT.read_bytes())!=report:
            raise ValueError('Audit mismatch')
    else:
        with OUT.open('x') as f:
            json.dump(report,f,indent=1)
    print(report['ceiling'])
    for m in ('online','qwen','selected_lexical','no_scope'):
        print(m,report['methods'][m])
