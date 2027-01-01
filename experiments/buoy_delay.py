"""E14. Stress the archived E13 students on unmarked delayed legal histories."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments import harbor_online as m, tide_online
from experiments.buoy_delay_arena import Panel, draw
from experiments.stride_arena import _prefix
from mqr.studies.buoy_delay import BlockFilter, Switch
from mqr.studies.harbor_checkpoint import load

PLAN = m.ROOT/'analysis/buoy_delay_plan.md'
POLICIES = ('fixed', 'first', 'active', 'random', 'sparse', 'known')


def layout(a: np.ndarray) -> tuple[int, ...]:
    return tuple(sorted(a[0,:20].tolist()))


def panel(seed: int) -> tuple[list[Panel], BlockFilter, list, str]:
    """Admit no training layout or repeated held-out block set for this student."""
    sources = [((seed-4000)*10000,45), (350000000+(seed-15301)*10000,80),
               (540000000+(seed-15301)*10000,80)]
    old = {tuple(sorted(_prefix(origin+i)[0])) for origin,n in sources for i in range(12*n)}
    reference = [np.array(_prefix(sources[-1][0]+j)) for j in range(4)]
    checks = [np.array(_prefix(sources[-1][0]+4+j)) for j in range(4)]
    gate = BlockFilter(np.vstack(reference).reshape(-1,4))
    trials = []
    seen = set()
    for j in range(32):
        p = draw(711100000+100*seed+j)
        for x in (*p.short, *p.suffix,p.clear,p.mixed):
            if layout(x) in old:
                raise ArithmeticError('Leak from prior lessons')
        new = {layout(x) for x in p.short}
        if new & seen or len(new) != 2:
            raise ArithmeticError('Repeated retained events')
        seen.update(new)
        trials.append(p)
    return trials, gate, [reference, checks], m.digest(np.array(sorted(seen),dtype='<i8').tobytes())


def histories(trials: list, gate: BlockFilter, encoder) -> dict:
    """Apply the same encoder to unfiltered histories and the actual write decisions."""
    x = {k:np.vstack([getattr(p,k) for p in trials]) for k in ('mixed','clear')}
    for mode in ['short','suffix']:
        for i in range(2):
            x[mode+str(i)] = np.vstack([getattr(p,mode)[i] for p in trials])
    a,b,n = gate.select(x['mixed'])
    first,last,k = gate.select(x['clear'])
    if not ((n == 6).all() and (k == 5).all() and np.array_equal(first,last)):
        raise ArithmeticError('Wrong signature count')
    x.update(match0=a,match1=b,selected=first)
    if any(not np.array_equal(x[f'short{i}'], x[f'match{i}']) for i in range(2)):
        raise ArithmeticError('Expected history missing')
    if not np.array_equal(x['selected'],x['short0']):
        raise ArithmeticError('Clear history missing')
    return {k:encoder.encode(b) for k,b in x.items()}


def questions(student, seed: int, family: str, prompts: tuple) -> list:
    """Choose 32 registered questions without looking up their held-out scores."""
    rng = np.random.default_rng([seed, 60152, int(family == 'E13')])
    prompts13, prompts12 = prompts
    if family == 'E13':
        ids,_,rules = m.course(seed)
        query = lambda key: prompts13[key][0]
        index = student.index
    else:
        ids,rules,_ = tide_online.course(seed-2000)
        query = lambda key: (m.tide_language.bodies('T', *key),prompts12[key][0])
        index = student.parent.index
    eligible = [j for j,i in enumerate(ids[:64]) if m.TRIPLES[i] in index]
    choose = rng.choice(eligible, 32, replace=len(eligible)<32)
    return [(int(ids[t]), query(m.TRIPLES[ids[t]]), rules[t]) for t in choose]


def evaluate(seed: int, family: str, student, trials: list[Panel], frames: dict,
             forms: list, encoder, prompts: tuple) -> dict:
    from types import SimpleNamespace
    rng = np.random.default_rng([seed, 60153, int(family == 'E13')])
    lengths = rng.permutation([5,7,9,11]).tolist()
    regimes = (np.repeat(np.arange(4)%2, lengths)+int(rng.integers(2)))%2
    changes = np.cumsum(lengths)[:-1]
    entries = questions(student, seed, family, prompts)
    teacher = m.truth if family == 'E13' else tide_online.label
    controllers = {k:Switch(k) for k in ('first','active','random','sparse')}
    follow = {}
    for name in ('mixed','match0','match1'):
        follow[name] = np.stack([m.sign(encoder.old.book.score(frames[name].base,forms[0][k]))
                                 for k in (0,1)], axis=1)
    rows = []
    for j, (t,(idx,(body,q),rule),p) in enumerate(zip(regimes,entries,trials,strict=True)):
        t = int(t)
        block = slice(32*j, 32*j+32)
        views = {k:SimpleNamespace(bits=frame.bits[block]) for k,frame in frames.items()}
        scores = {k: student.answer(view,body,q) for k,view in views.items()}
        if family == 'E12':
            if any(not np.array_equal(scores[k],student.parent.answer(v,body,q))
                   for k,v in views.items()):
                raise ArithmeticError('Old E12 answer drift on the new input')
        action = {k:m.sign(v) for k,v in scores.items()}
        targets = np.stack([teacher(x,rule) for x in p.labels])
        if not np.array_equal(action['selected'],action['short0']):
            raise ArithmeticError('Filtered answer changed')
        if any(not np.array_equal(action['match'+str(i)],action['short'+str(i)]) for i in range(2)):
            raise ArithmeticError('Retained history changed')
        options = np.stack((action['match0'],action['match1']))
        short = np.stack((action['short0'],action['short1']))
        long = np.stack((action['suffix0'],action['suffix1']))
        lottery = int(rng.integers(32))
        log = dict(key=idx, active=t, change=bool(j in changes),
                   short=float((short == targets).mean()), suffix=float((long == targets).mean()),
                   suffix_changed=float((long != short).mean()),
                   clear_fixed=float((action['clear']==targets[0]).mean()),
                   clear_selected=float((action['selected']==targets[0]).mean()),
                   clear_changed=float((action['clear']!=short[0]).mean()),
                   hidden_disagreement=float((targets[0]!=targets[1]).mean()),
                   same_input_first=float((options[0]==targets).mean()),
                   same_input_fixed=float((action['mixed']==targets).mean()),
                   same_input_bound=float(1-.5*(targets[0]!=targets[1]).mean()),
                   option_disagreement=float((options[0]!=options[1]).mean()),
                   runs={})
        if max(log['same_input_first'],log['same_input_fixed']) > log['same_input_bound']:
            raise ArithmeticError('Hidden label leaked')
        for key in POLICIES:
            if key in controllers:
                policy = controllers[key]
                chosen = policy.choice
                a,buy = policy.offer(options,lottery)
            else:
                chosen = t if key == 'known' else -1
                a = options[t] if key == 'known' else action['mixed']
                buy = np.zeros(32,dtype=bool)
            ep = p.game()
            ep.play(a)
            branch,_ = ep.reply()
            second = follow[('mixed','match0','match1')[chosen+1]][block][np.arange(32),branch]
            ep.finish(second)
            verdict = ep.feedback(targets[t],buy)
            if (ep.complete != 32 or ep.paid != int(buy.sum())
                    or verdict != (a[buy] == targets[t,buy]).tolist()):
                raise ArithmeticError('Invalid transaction')
            if key in controllers:
                policy.settle(verdict)
            log['runs'][key] = dict(choice=chosen, paid=ep.paid,
                                    buy=np.flatnonzero(buy).tolist(), verdict=verdict,
                                    hit=int((a==targets[t]).sum()), issued=m.packed(a))
        rows.append(log)
    return dict(lengths=lengths, rows=rows)


def study(seed: int, event: np.ndarray, forms: list, prompts: tuple, check: dict) -> dict:
    raw = (m.DATA/f'harbor_{seed}_64.e13').read_bytes()
    parent, root = m.ancestor(seed,event)
    if check['parent'] != root or check['sha256'] != m.digest(raw) or check['seed'] != seed:
        raise ValueError('Archived parent or student changed')
    student, _ = load(raw,parent,root)
    m.verify(student)
    trials, gate, witnesses, digest = panel(seed)
    encoder = m.GuardedEncoder(parent.parent.parent,event)
    proof = encoder.verify(*witnesses)
    if not proof['folded']:
        raise ArithmeticError('Unverified folding')
    frames = histories(trials,gate,encoder)
    result = dict(seed=seed, archive=m.digest(raw), layout=digest, signature=gate.value.tolist(),
                  mask=gate.keep.tolist(), state=frames['clear'].state_bytes, families={})
    for family in ('E12','E13'):
        result['families'][family] = evaluate(seed,family,student,trials,frames,forms,encoder,prompts)
    m.verify(student)
    return result


def summarize(students: list, family: str) -> dict:
    rows = [s['families'][family]['rows'] for s in students]
    indices = np.random.default_rng(60151).integers(len(rows),size=(10000,len(rows)))

    def interval(values: list | np.ndarray) -> list[float]:
        x = np.array(values)
        return [float(x.mean()),*np.quantile(x[indices].mean(1),[.025,.975]).tolist()]

    stats = {k:interval([np.mean([r[k] for r in group]) for group in rows])
             for k in rows[0][0] if k not in ('key','active','change','runs')}
    stats['select_gain'] = interval([np.mean([r['clear_selected']-r['clear_fixed'] for r in g])
                                     for g in rows])
    runs, scores = {}, {}
    for k in POLICIES:
        a = np.array([[r['runs'][k]['hit']/32 for r in group] for group in rows])
        pay = np.array([[r['runs'][k]['paid'] for r in group] for group in rows])
        mask = np.array([[r['change'] for r in group] for group in rows])
        scores[k] = a.mean(1)
        runs[k] = dict(accuracy=interval(scores[k]), paid=int(pay.sum()),
                       change=interval(a[mask].reshape(len(rows),3).mean(1)),
                       stable=interval(a[~mask].reshape(len(rows),29).mean(1)))
    gains = {a+'-'+b:interval(scores[a]-scores[b]) for a,b in
             [('active','random'),('active','first'),('active','known'),('sparse','first')]}
    return dict(stats=stats,runs=runs,gains=gains)


def main() -> None:
    forms = m.inputs()
    prompts = m.harbor_prompt.bank()[0], m.tide_language.questions()
    previous = json.loads((m.ROOT/'analysis/results/harbor_replay.json').read_text())
    students = []
    for seed,check in zip(m.SEEDS,previous['students'],strict=True):
        students.append(study(seed,*forms,prompts,check))
        print(seed,flush=True)
    summary = {name:summarize(students,name) for name in ('E12','E13')}
    paths = len(students)*len(POLICIES)*2*32*32
    src = [PLAN,Path(__file__),m.ROOT/'mqr/studies/buoy_delay.py',Path(__file__).with_name('buoy_delay_arena.py')]
    out = dict(paths=paths,summary=summary,students=students,
               sha256={str(f.relative_to(m.ROOT)):m.digest(f.read_bytes()) for f in src})
    (m.ROOT/'analysis/results/buoy_delay.json').write_text(json.dumps(out,allow_nan=False)+'\n')
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    main()
