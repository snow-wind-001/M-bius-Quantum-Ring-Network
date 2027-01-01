"""E16 frozen movie-title embeddings. Local cache only, no ratings in the archive."""
from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter
import zipfile

import numpy as np

from experiments.harbor_natural import DATA, ROOT, source, partitions

CACHE = ROOT/'.external/keel_ratings.npz'
OUT = ROOT/'analysis/results/keel_ratings.json'


def encode() -> None:
    import torch

    from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen

    tic = perf_counter()
    torch.set_num_threads(1)
    records, genre = source()
    old = partitions(records)[0]
    with zipfile.ZipFile(DATA) as src:
        films = src.read('ml-1m/movies.dat').decode('latin1').splitlines()
    items = [a.split('::') for a in films]
    ids = np.array([int(row[0]) for row in items])
    texts = [f'Movie title: {row[1]}. Genre:' for row in items]
    model, tokenizer = load_frozen(DEFAULT_MODEL, 'cuda')
    tokenizer.padding_side = 'left'
    started = perf_counter()
    rows = []
    for i in range(0,len(texts),32):
        tok = tokenizer(texts[i:i+32],padding=True,return_tensors='pt').to(model.device)
        mask = tok.attention_mask
        pos = (mask.cumsum(1)-1).masked_fill(mask == 0, 0)
        with torch.no_grad():
            out = model.model(input_ids=tok.input_ids, attention_mask=mask, position_ids=pos,
                              use_cache=False, output_hidden_states=True, return_dict=True)
            rows.append(out.hidden_states[18][:,-1].cpu().numpy())
            del out
    timing = perf_counter()-started
    x = np.zeros((len(genre),1024))
    x[ids] = np.vstack(rows)
    calibration = np.unique(old[:,1])
    x[ids] -= x[calibration].mean(0)
    v = np.linalg.eigh(x[calibration].T @ x[calibration])[1][:,-8:]
    z = x @ v
    norms = np.linalg.norm(z,axis=1,keepdims=True)
    assert np.min(norms[ids])>0
    z /= np.maximum(norms,1.e-12)
    np.savez(CACHE,title=z)
    result = dict(catalog_size=len(ids),calibration_items=len(calibration),
                  model='Qwen3-0.6B',frozen=sum(p.numel() for p in model.parameters()),
                  torch=torch.__version__,gpu=torch.cuda.get_device_name(),
                  peak=torch.cuda.max_memory_allocated(), title_bytes=z.nbytes,
                  time_s=perf_counter()-tic, encode_s=timing,
                  sha256=sha256(CACHE.read_bytes()).hexdigest())
    OUT.write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':
    encode()
