"""E14 paired control without the original four-move cadence."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments import buoy_delay as base, harbor_online as m
from experiments.buoy_delay_arena import Panel, _validate, teacher
from mqr.studies.buoy_delay_jitter import select

PLAN = m.ROOT/'analysis/buoy_delay_jitter_plan.md'


def perturb(trial: Panel, seed: int) -> np.ndarray:
    """Interleave 18 distractor pairs. Keep all physical stones and the same five real events."""
    original = trial.short[0].reshape(32,5,4)
    # This partition belongs only to the generator. select() receives just the stream.
    noise = trial.clear[~np.isin(trial.clear, trial.short[0][0])].reshape(32,18,2)
    rng = np.random.default_rng(seed)
    noise = noise[:,rng.permutation(18)]
    slots = set(rng.permutation(23)[:5].tolist())
    event, other = iter(original.swapaxes(0,1)),iter(noise.swapaxes(0,1))
    moves = np.hstack([next(event) if j in slots else next(other) for j in range(23)])
    true_starts = 2*(np.array(sorted(slots))+np.arange(5))
    raw = np.hstack([moves[:,i:i+4] for i in true_starts])
    if (_validate(moves).position_key() != trial.root.position_key()
            or not np.array_equal(teacher(raw),trial.labels[0]) or not np.array_equal(raw,trial.short[0])):
        raise ArithmeticError('Changed the retained history')
    return moves


def study(check: dict, event: np.ndarray, prompts: tuple) -> dict:
    seed = check['seed']
    raw = (m.DATA/f'harbor_{seed}_64.e13').read_bytes()
    if m.digest(raw) != check['archive']:
        raise ValueError('Archive changed')
    parent, root = m.ancestor(seed,event)
    student, _ = base.load(raw,parent,root)
    m.verify(student)
    panels, gate, proof, digest = base.panel(seed)
    if digest != check['layout']:
        raise ArithmeticError('Layout changed')
    encoder = m.GuardedEncoder(parent.parent.parent,event)
    if not encoder.verify(*proof)['folded']:
        raise ArithmeticError('Unverified state')
    histories = np.vstack([perturb(p, 713500000+100*seed+i) for i,p in enumerate(panels)])
    real = np.vstack([p.short[0] for p in panels])
    counts, greedy, best = select(gate,histories)
    batches = dict(fixed=histories, greedy=greedy, marginal=best, known=real)
    frames = {k:encoder.encode(x).bits for k,x in batches.items()}
    entries = base.questions(student,seed,'E13',prompts)
    scores = {k:[] for k in frames}
    for j,(p,(idx,(body,q),rule)) in enumerate(zip(panels,entries,strict=True)):
        if idx != check['families']['E13']['rows'][j]['key']:
            raise ArithmeticError('Query pair changed')
        label = m.truth(p.labels[0],rule)
        for key,bits in frames.items():
            view = SimpleNamespace(bits=bits[32*j:32*j+32])
            a = m.sign(student.answer(view,body,q))
            scores[key].append(float((a==label).mean()))
    out = dict(unique=float(np.mean(counts==1)), hypotheses=float(counts.mean()),
               max_hypotheses=int(counts.max()), rows=len(counts))
    for key in batches:
        out[key] = float(np.mean(scores[key]))
        if key in ('greedy','marginal'):
            equal = (batches[key] == real).reshape(-1,5,4).all(2)
            out[key+'_all'] = float(equal.all(1).mean())
            out[key+'_positions'] = float(equal.mean())
    out.update(gain=out['marginal']-out['greedy'],lift=out['marginal']-out['fixed'])
    return dict(seed=seed, measures=out, actions=scores,
                layout=m.digest(histories.astype('u1').tobytes()))


def main() -> None:
    path = m.ROOT/'analysis/results/buoy_delay.json'
    prior = json.loads(path.read_text())
    event,_ = m.inputs()
    prompts = m.harbor_prompt.bank()[0],None
    rows = []
    for entry in prior['students']:
        rows.append(study(entry,event,prompts))
        print(entry['seed'],flush=True)
    indices = np.random.default_rng(60151).integers(len(rows),size=(10000,len(rows)))
    summary = {}
    for k in rows[0]['measures']:
        x = np.array([r['measures'][k] for r in rows])
        summary[k] = [float(x.mean()),*np.quantile(x[indices].mean(1),[.025,.975]).tolist()]
    files = (path,PLAN,Path(__file__),m.ROOT/'mqr/studies/buoy_delay_jitter.py')
    result = dict(summary=summary, students=rows,
                  sha256={str(p.relative_to(m.ROOT)):m.digest(p.read_bytes()) for p in files})
    (path.parent/'buoy_delay_jitter.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(summary,flush=True)


if __name__ == '__main__':
    main()
