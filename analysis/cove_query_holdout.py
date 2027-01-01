"""Independent frozen, single-use holdout for the E36 Chinese address patch."""
from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np
import torch

from experiments import loom_shift_encode as base
from experiments.cove_query import clear_scores
from experiments.cove_query_encode import DETAIL, digest
from experiments.loom_encode import Encoder
from mqr.studies.cove_query_words import NEW
from mqr.studies.tidal_words import ROOT, OUT

DECK = ROOT/'analysis/cove_query_holdout.json'
RESULT = OUT/'cove_query_holdout.json'


def check() -> list:
    assert digest(ROOT/'mqr/studies/cove_query.py') == 'a6d6e9af50f5a7182fad855e485f7efae6f418d89225d0363b29edf875532e2d'
    assert digest(ROOT/'experiments/cove_query.py') == 'b7b68b1d3676775b8bf37c830b9fb71759f8ddb6b0de08a3604a0f5c52d1d7bf'
    assert digest(DECK) == '502f5ca2a752f790d16217d7b607c4fcaea8da05f10858497c66eecce1b93a04'
    data = json.loads(DECK.read_text())
    assert len(data) == 24 and len({t for j, k, t in data}) == 24
    assert all(j in (0, 1) and k in range(6) and isinstance(t, str) for j, k, t in data)
    return data


def generate(data: list) -> dict:
    if RESULT.exists():
        raise FileExistsError('Holdout already scored')
    from experiments.bridge_qwen import DEFAULT_MODEL
    torch.set_num_threads(1)
    model = json.loads(DETAIL.read_text())['model']
    assert model == {key:digest(DEFAULT_MODEL/key) for key in model}
    e = Encoder()
    base.load()
    with np.load(base.FILE, allow_pickle=False) as f:
        neutral = f['neutral']
    start = perf_counter()
    logits = {s:(base.channel(e, [s], bool(j))[0]-neutral[j]).tolist() for j, _, s in data}
    return dict(tokens=e.tokens, seconds=perf_counter()-start, model=model, logits=logits)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--collect', action='store_true')
    args = parser.parse_args()
    data = check()
    scores = generate(data) if args.collect else json.loads(RESULT.read_text())['record']
    grades = {str(j): clear_scores([row for row in data if row[0] == j], {k:np.array(v) for k,v in scores['logits'].items()}) for j in (0, 1)}
    obj = dict(record=scores, overlap=sum(t in NEW for _, _, t in data), grades=grades)
    text = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)+'\n'
    if args.collect:
        with RESULT.open('x') as f:
            f.write(text)
    else:
        assert RESULT.read_text() == text
    print('Overlap', obj['overlap'], [g['count'] for g in grades.values()])


if __name__ == '__main__':
    main()
