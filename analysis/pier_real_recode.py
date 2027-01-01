"""Post hoc. E34 hidden orientations, E35 frozen query, no closed-loop adaptation."""
from __future__ import annotations

import argparse
import json
from hashlib import sha256

import numpy as np
import torch

from analysis.prism_real_check import cues
from experiments import harbor_real as previous
from experiments import pier_real as current

OUT = current.ROOT/'analysis/results/pier_real_recode.json'
PLAN = current.ROOT/'analysis/pier_real_recode_plan.md'
LOCK = '03da1bd9c0c495a47a3f637d1685035b6326eb7fd1c9028749af4fde32f9861b'


def orient(train: np.ndarray, paid: np.ndarray, exam: np.ndarray, weighted: bool) -> np.ndarray:
    """Only the purchased labels reveal the student's codebook. An exact tie guesses 0."""
    # Positive native score means canonical class 0, including an exact zero.
    votes = (1.-2.*paid) * (train if weighted else np.where(train < 0., -1., 1.))
    total = votes.sum(axis=1)
    return np.where(total[:,None] == 0., 0, (exam < 0.) ^ (total[:,None] < 0.)).astype(int)


def assess(model, tok, raw: bytes) -> dict:
    current.require(sha256(PLAN.read_bytes()).hexdigest()==LOCK, 'recode protocol')
    texts, labels, source, info = previous.data(raw)
    streams = [[stream[3]] for stream in source]
    rows = [(2,row[-2][1],row[-1][1]) for row in texts]
    clean = np.zeros((len(texts),3))
    for i in range(0,12,2):
        group = streams[i:i+2]
        q, _ = current.encode(model,tok,rows,group)
        loc = np.concatenate([ids for course in group for ids in course[0]])
        clean[loc] = q.score[loc].cpu().numpy()
        del q
    train, test = (np.stack([stream[0][j] for stream in streams]) for j in range(2))
    original = np.random.default_rng(3402).permutation(np.arange(12)%2)
    semantic = labels[test] ^ original[:,None]
    key = np.array([cues(a[1]) for a in rows])[test]
    valid = key > 0
    result = {}
    for j,name in enumerate(('agent','user','pair','mean')):
        score = clean[:,j] if j<3 else clean.mean(1)
        z = score[test]
        truth = (z < 0.) == semantic
        tab = {}
        for weighted in (False,True):
            curves = []
            for k in range(9):
                paid = train[:,:k]
                pred = orient(score[paid], labels[paid], z, weighted)
                curves.append((pred == labels[test]).sum(1).tolist())
            tab['weighted' if weighted else 'majority'] = curves
        result[name] = dict(canonical=int(truth.sum()), with_cue=int(truth[valid].sum()),
                            without_cue=int(truth[~valid].sum()), **tab)
    return dict(plan=LOCK,used_split=info['split'], model=current.file_digest(current.DEFAULT_MODEL/'model.safetensors'),
                digest=sha256(clean.tobytes()).hexdigest(), available_cues=int(valid.sum()),
                cue_correct=int(((key[valid]-1)==semantic[valid]).sum()), arms=result)


def save(result: dict, verify: bool) -> None:
    if verify:
        stored = json.loads(OUT.read_text())
        current.require(result == stored, 'recode replay')
    else:
        OUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    opts = parser.parse_args()
    current.setup()
    raw = current.download()
    model, tok = current.load_frozen(current.DEFAULT_MODEL,'cuda')
    save(assess(model,tok,raw),opts.verify)
