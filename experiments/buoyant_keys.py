"""Encode each public phrase independently with the frozen E25 seven-view encoder."""
from hashlib import sha256
import json
from time import perf_counter

import torch

from experiments.shoal_loop_views import ViewEncoder
from mqr.studies.buoyant_words import CACHE, ROOT, WORDS, signature


def main() -> None:
    torch.set_num_threads(1)
    assert len(set(WORDS)) == len(WORDS) == 72
    start = perf_counter()
    encoder = ViewEncoder()
    setup = perf_counter() - start
    keys = {}
    for i in range(0, len(WORDS), 8):
        group = WORDS[i:i+8]
        for sentence, row in zip(group, encoder.encode(group).cpu(), strict=True):
            keys[sentence] = row.tolist()
    data = dict(keys=keys, signature=signature(), encoder=sha256(
        (ROOT/'experiments/shoal_loop_views.py').read_bytes()).hexdigest(),
        tokens=encoder.tokens, neutral=encoder.ref_tokens, seconds=perf_counter()-start, setup=setup)
    CACHE.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n')
    print(len(keys), data['tokens'], data['seconds'])


if __name__ == '__main__':
    main()
