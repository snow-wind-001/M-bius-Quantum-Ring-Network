"""Post-hoc action vote over all legal parses of the same delayed E13 question."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments import buoy_delay as base, buoy_delay_jitter as jitter, harbor_online as m
from mqr.studies.buoy_delay import BlockFilter, signatures
from mqr.studies.buoy_delay_jitter import decode
from mqr.studies.buoy_delay_vote import vote
from mqr.studies.orbit_state import _unpack


def measure(entry: dict, event: np.ndarray, prompts: dict) -> dict:
    seed = entry['seed']
    parent, root = m.ancestor(seed,event)
    student, _ = base.load((m.DATA/f'harbor_{seed}_64.e13').read_bytes(),parent,root)
    m.verify(student)
    origin = 540000000+(seed-15301)*10000
    gate = BlockFilter(np.array([base._prefix(origin+i) for i in range(4)]).reshape(-1,4))
    trials = [base.draw(711100000+100*seed+j) for j in range(32)]
    h = np.vstack([jitter.perturb(p,713500000+100*seed+j) for j,p in enumerate(trials)])
    if m.digest(h.astype('u1').tobytes()) != entry['layout']:
        raise ArithmeticError('Changed histories')
    windows = np.stack([h[:,k:k+4] for k in range(0,54,2)],1)
    allowed = ((signatures(windows) == gate.value) | ~gate.keep).all(2)
    compact = windows[allowed]
    encoder = m.GuardedEncoder(parent.parent.parent,event)
    bits = np.ones((*allowed.shape,4),dtype=int)
    bits[allowed] = _unpack(encoder.old._close(compact[:,:3],compact[:,3]))
    totals,_,marginal = decode(allowed)
    audit = bits[np.arange(len(bits))[:,None],marginal]
    questions = base.questions(student,seed,'E13',(prompts,None))
    hits, ties = [],0
    for j,(idx,(text,q),rule) in enumerate(questions):
        subset = slice(j*32,j*32+32)
        code = student.read(m.TRIPLES[idx],q)
        out, counts = vote(allowed[subset],bits[subset],code,q.bias)
        expected = m.truth(trials[j].labels[0],rule)
        if not np.array_equal(counts.sum(1),totals[subset]):
            raise ArithmeticError('Number of marginalizations')
        baseline = m.sign(student.answer(jitter.SimpleNamespace(bits=audit[subset]),text,q))
        if float(np.mean(baseline == expected)) != entry['actions']['marginal'][j]:
            raise ArithmeticError('Original archived output mismatch')
        _,table,direction = m.parts(code)
        ties += int((counts @ (direction*m.TABLES[table]) == 0).sum())
        hits.append(float(np.mean(out == expected)))
    return dict(seed=seed,actions=hits,ties=ties,
                accuracy=float(np.mean(hits)),gain=float(np.mean(hits)-entry['measures']['marginal']))


def main() -> None:
    path = m.ROOT/'analysis/results/buoy_delay_jitter.json'
    previous = json.loads(path.read_text())
    event,_ = m.inputs()
    bank = m.harbor_prompt.bank()[0]
    rows = []
    for row in previous['students']:
        rows.append(measure(row,event,bank))
        print(row['seed'],flush=True)
    indices = np.random.default_rng(60151).integers(32,size=(10000,32))
    summary = {'ties':sum(r['ties'] for r in rows)}
    for name in ('accuracy','gain'):
        x = np.array([s[name] for s in rows])
        summary[name] = [float(x.mean()),*np.quantile(x[indices].mean(1),[.025,.975]).tolist()]
    files = [path,Path(__file__),m.ROOT/'mqr/studies/buoy_delay_vote.py']
    report = dict(summary=summary,students=rows,posthoc=True,
                  sha256={str(p.relative_to(m.ROOT)):m.digest(p.read_bytes()) for p in files})
    (path.parent/'buoy_delay_vote.json').write_text(json.dumps(report,allow_nan=False)+'\n')
    print(summary)


if __name__ == '__main__':
    main()
