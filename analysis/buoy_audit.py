"""E14 read-only replay. Counterfactual row statistics never enter the learner."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from experiments import buoy_online as base
from experiments.buoy_text import HAN, NAMES, design, registered
from mqr.studies.buoy_query import Reader

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'analysis/results/buoy_audit.json'
SOURCE = ROOT/'analysis/results/buoy_summary.json'
MODES = ('full','isotropic','both_off','free','linear','random','fresh','reset_metric')
TASKS = 'ABNU'
FEES = (0, 1, 2, 4, 8, 12, 16, 20, 24)


def check(cond: bool, reason: str) -> None:
    if not cond:
        raise ArithmeticError(reason)


def labels(moves: np.ndarray, rule: tuple) -> np.ndarray:
    """Recompute 32 teacher signs from physical first-black placements, not encoded features."""
    x = moves[:, :20:4]
    k = sum((x[:,i//2] % 10 >= 5 if i%2 else x[:,i//2] >= 50).astype(int)
            for i in rule[:3])
    return np.where(k == 2 if rule[3] else k >= 2, rule[4], -rule[4])


def bits(s: str) -> np.ndarray:
    """Parse packed decisions in row order."""
    return np.array([1 if c=='1' else -1 for c in f'{int(s,16):032b}'])


def semantic_target(text: str) -> tuple[int, ...]:
    """Evaluator-only hand interpretation of archive names and the exact test grammar."""
    parts = text.split('. ')
    _, first, _, second = parts[0].split()
    index = {**{v:i for i,v in enumerate(NAMES)}, **{v:i for i,v in enumerate(HAN)}}
    if parts[1].startswith('In these notes'):
        words = parts[1].split()
        mapping = {words[5]:words[3], words[9]:words[7]}
        kept = mapping[parts[2].split('keep the ')[1].split()[0]]
    else:
        extras = []
        for clause in parts[1:3]:
            w = clause.split()
            positive = w[-2] in ('keep','retain','include')
            check(positive or w[-2] in ('drop','discard','remove'), 'Unexpected verb')
            if positive != ('not' in w):
                extras.append(w[-1])
        check(len(extras)==1,'Invalid polarity')
        kept = extras[0]
    return tuple(sorted(index[x] for x in (first,second,kept)))


def text_audit() -> dict:
    """Cross-check every visible utterance against its hidden target, with no use in fitting."""
    utterances = Counter()
    for seed in range(15301,15333):
        sessions, probes = design(seed,registered(seed))
        for pair,_,prompts in sessions+probes:
            by_family = {}
            for f, cell, text, t in prompts:
                check(semantic_target(text)==pair[t], 'Gold option differs from command meaning')
                utterances[f] += 1
                if len(prompts)>1:
                    by_family.setdefault(f, []).append((text,t))
            if by_family:
                check(set(by_family)==set('ABNUHZR'),'Missing exam family')
                for rows in by_family.values():
                    check(len(set(x for x,_ in rows))==4 and sorted(t for _,t in rows)==[0,0,1,1],
                          'Unbalanced four-way intervention')
    return dict(utterances)


def protected_choices(cache: dict) -> dict:
    """Replay full using paid columns. Check actual top choice on each reference after anchoring."""
    totals = Counter()
    for seed in range(15301,15333):
        d = json.loads((base.DATA/f'buoy_{seed}.json').read_bytes())
        titles = [base.harbor_prompt.bodies(k)[0] for k in registered(seed)]
        bank = base.Library(titles,[cache[t] for t in titles])
        reader, saved = Reader(), []
        for task in TASKS:
            for r in d['stages'][task]['full']['records']:
                q = bank.match(r['text'], cache[r['text']])
                paid = np.tile(np.array(r['seen'])[:,None], (1,32))
                index, _, _ = reader.offer(q,paid,r['row'])
                check(index==r['choice'], 'Paid-column replay')
                n = len(reader.anchors)
                effect = reader.settle(r['correct'])
                check(effect['step']==r['step'] and effect['anchors']==r['anchors'], 'Step drift')
                if len(reader.anchors)>n:
                    top = int(q.indices[(q.features @ reader.w).argmax()])
                    saved.append(dict(q=q, top=top, pre=index, target=r['target'], changed=False))
                for old in saved:
                    x = old['q']
                    old['last'] = int(x.indices[(x.features @ reader.w).argmax()])
                    old['changed'] |= old['last']!=old['top']
        for old in saved:
            totals.update(anchors=1, multi=int(len(old['q'].indices)>2),
                          pre_wrong=int(old['pre']!=old['target']),
                          changed_at_write=int(old['top']!=old['pre']),
                          changed_later=int(old['changed']), final_changed=int(old['last']!=old['top']))
    return dict(totals)


def sampling(actions: np.ndarray, y: np.ndarray, goal: int) -> dict:
    """Evaluate row selection over all starting locations at fixed policy outputs."""
    n = actions.shape[1]
    votes = (actions > 0).sum(0)
    distance = np.abs(votes - len(actions)/2)
    ties = np.flatnonzero(distance == distance.min()).tolist()
    rows = [min(ties, key=lambda k:(k-i)%n) for i in range(n)]
    wrong = actions[goal] != y
    split = (votes > 0) & (votes < len(actions))
    isolated = (actions == y).sum(0) == 1
    return dict(ties=len(ties), candidates=len(actions),
                variation=.5*sum(abs(rows.count(i)/n-1/len(ties)) for i in ties),
                **{name:dict(misleading=float((wrong & split)[ids].mean()),
                             informative=float(split[ids].mean()),
                             isolated_target=float((isolated & ~wrong)[ids].mean()))
                   for name, ids in [('scan',rows),('uniform',ties),('random',np.arange(n))]})


def measure(records: list) -> dict:
    """One stream. Misleading is an unconditioned rate per paid row."""
    return dict(n=len(records), uneven=sum(r['variation']>1.e-14 for r in records),
                **{name:float(np.mean([r[name] for r in records]))
                   for name in ('ties','variation')},
                **{name:{k:float(np.mean([r[name][k] for r in records]))
                         for k in records[0][name]} for name in ('scan','uniform','random')})


def replay(student: Reader, item: tuple, record: dict) -> None:
    """The reader sees only query, archived actions, start and paid Boolean."""
    query, scores, start, arena, follow, y, answer, text = item
    choice, action, row = student.offer(query,scores,start)
    check(choice == record['choice'] and row == record['row'] and
          np.array_equal(action,bits(record['action'])), 'Pre-feedback choice or row')
    check(query.indices.tolist()==record['candidates'] and scores[:,row].tolist()==record['seen']
          and text==record['text'] and answer==record['target'], 'Inputs')
    check(int((action==y).sum())==record['hits'], 'First-action hits')
    game = arena.fork()
    game.play(action)
    branch, _ = game.reply()
    second = follow[np.arange(32), branch]
    check(np.array_equal(second,bits(record['second'])), 'Second action')
    game.finish(second)
    check(game.complete==32 and game.paid==0, 'Early settlement')
    verdict = game.feedback(y,np.arange(32)==row)
    check(game.paid==1 and verdict==[record['correct']] and type(record['correct']) is bool,
          'Invalid payment')
    effect = student.settle(record['correct'])
    check(all(effect[k]==record[k] for k in effect), 'Weight or anchor trace')


def exam_scores(items: list, scores: dict, weights: np.ndarray) -> np.ndarray:
    """Regrade every first choice and action, including retrieval failures."""
    f = np.stack([q[0].features for q in items])
    logits = (weights @ f.reshape(128,-1).T).reshape(-1,32,4)
    ix = logits.argmax(2)
    check(ix.astype('u1').tobytes().hex()==scores['choices'], 'Exam choices')
    ids = np.stack([x[0].indices for x in items])
    target = np.array([x[1] for x in items])
    ok = ids[np.arange(32),ix] == target
    acts = np.stack([x[2] for x in items])[np.arange(32),ix]
    y = np.stack([x[3] for x in items])
    oracle = np.stack([x[6] for x in items])
    action = (acts==y).mean((1,2))
    route = ok.mean(1)
    check(route.tolist()==scores['route'] and action.tolist()==scores['action']
          and ok.reshape(-1,8,4).all(2).mean(1).tolist()==scores['four'], 'Question grades')
    check((oracle==y).mean()==scores['oracle'] and
          (scores['oracle']-action).tolist()==scores['regret'] and
          (ids==target[:,None]).any(1).mean()==scores['recall'], 'Attribution')
    return route


def study(seed: int, cache: dict, metadata: dict) -> tuple:
    blob = (base.DATA/f'buoy_{seed}.json').read_bytes()
    d = json.loads(blob)
    check(sha256(blob).hexdigest()==metadata['log'] and seed==d['seed']==metadata['seed']
          and d['plan']==sha256(base.PLAN.read_bytes()).hexdigest(), 'Identity')
    train, exam, meta = base.prepare(seed,cache)
    check(all(v==metadata[k]==d[k] for k,v in meta.items()), 'Parent, cost or layout change')
    bank = registered(seed)
    sessions, probes = design(seed,bank)
    groups = [frozenset(pair[0]+pair[1]) for pair,_,_ in sessions+probes]
    check(len(set(groups))==104 and all(len(g)==4 for g in groups), 'Four-name leakage')
    check(all(set(combinations(sorted(g),3))<=set(bank) for g in groups[96:]), 'Test candidate support')
    for k in range(4):
        cells = [x[2][0][1] for x in sessions[k*24:(k+1)*24]]
        check(Counter(cells)=={i:6 for i in range(4)}, 'Unbalanced training')
    ids,_,rules = base.course(seed)
    rulebook = {base.TRIPLES[i]:r for i,r in zip(ids,rules)}
    stats = []
    for i, (q,scores,start,arena,_,y,answer,_) in enumerate(train):
        check(np.array_equal(labels(arena.moves,rulebook[bank[answer]]),y), 'Teacher sign')
        goal = q.indices.tolist().index(answer)
        stats.append(sampling(scores,y,goal))
        best = np.abs(scores.sum(0))
        selected = next((start+j)%32 for j in range(32) if best[(start+j)%32]==best.min())
        for mode in MODES:
            row = d['stages'][TASKS[i//24]][mode]['records'][i%24]['row']
            check(row==(start if mode=='random' else selected),'Sampling changed')
    for j, (pair,_,prompts) in enumerate(probes):
        moves = base.draw(731000000+1000*(seed-15301)+96+j,12+2*((96+j)%7)).moves
        for f, cell, text, t in prompts:
            q, answer, _, y, _, recorded, _ = exam[f][4*j+cell]
            check(bank[answer]==pair[t] and recorded==text and
                  np.array_equal(labels(moves,rulebook[pair[t]]),y), 'Test target')
            if f!='Z':
                check({bank[n] for n in q.indices} == set(combinations(sorted(groups[96+j]),3)),
                      'Candidate list')
    agents = {k:Reader(k) for k in MODES[:-2]}
    weights = {0:np.zeros_like(agents['full'].w)}
    for j, f in enumerate(TASKS):
        agents['fresh'] = Reader()
        agents['reset_metric'] = deepcopy(agents['full'])
        agents['reset_metric'].memory = []
        for name, student in agents.items():
            part = d['stages'][f][name]
            check(len(part['records'])==24 and len(part['indices'])==9,'Schedule')
            for i in range(25):
                if i in FEES:
                    weights[part['indices'][FEES.index(i)]] = student.w.copy()
                if i<24:
                    replay(student,train[24*j+i],part['records'][i])
    check(set(weights)==set(range(289)), 'Checkpoint index collision')
    w = np.stack([weights[i] for i in range(289)])
    levels = {f:exam_scores(items,d['scores'][f],w) for f, items in exam.items()}
    rows = {}
    for mode in MODES:
        result = {}
        for f in TASKS:
            hits = levels[f][d['stages'][f][mode]['indices']]*32
            n80 = min([b for b, n in zip(FEES,hits) if n>=26]+[25])
            result[f] = [n80,int(hits[-1]>=26)]
        rows[mode] = result
    return rows,stats,dict(seed=seed,sampling=measure(stats),old=meta['paid_before'])


def interval(x: list) -> list:
    """Partially shared layouts within streams. Resample only whole parent students."""
    data = np.array(x,dtype=float)
    check(data.shape==(32,), 'All 32 streams required')
    resampled = np.random.default_rng(19322).integers(0,32,(10000,32))
    return [float(data.mean()),*np.quantile(data[resampled].mean(1),[.025,.975]).tolist()]


def main() -> None:
    raw = SOURCE.read_bytes()
    report = json.loads(raw)
    cache = base.cached()
    records, data, people = [], [], []
    for seed, meta in zip(range(15301,15333), report['students'], strict=True):
        rows, stats, student = study(seed,cache,meta)
        for name in MODES:
            for task in TASKS:
                ref = report['records'][seed-15301][name][task]
                check(rows[name][task]==[ref['fee'],int(ref['passed'])], 'Endpoint mismatch')
        records.append(rows)
        data.extend(stats)
        people.append(student)
        print('Verified',seed,flush=True)
    check(sum(x['old'] for x in people)==report['prior'], 'Upstream cost')
    comparisons = {}
    for mode in MODES[1:]:
        delta = {}
        for j, key in enumerate(('fee','pass_rate')):
            diff = [sum(d['full'][t][j]-d[mode][t][j] for t in 'BNU')/3 for d in records]
            delta[key] = interval(diff)
            check(np.allclose(delta[key],report['comparisons'][mode][key],rtol=0,atol=1.e-12),
                  'Paired result')
        delta['pass'] = bool(delta['fee'][2]<0 and delta['pass_rate'][1]>-.03)
        check(delta['pass']==report['comparisons'][mode]['pass'],'Primary decision')
        comparisons[mode] = delta
    diffs = {k:interval([x['sampling']['scan'][k]-x['sampling']['uniform'][k] for x in people])
             for k in ('misleading','informative','isolated_target')}
    grouped = {str(k):measure([r for r in data if r['candidates']==k])
               for k in sorted({r['candidates'] for r in data})}
    result = dict(summary=sha256(raw).hexdigest(), streams=len(people), modes=len(MODES),
                  utterances=text_audit(),
                  protected=protected_choices(cache),
                  transactions=32*8*96, paid=32*8*96, per_deployment=96,
                  comparisons=comparisons, by_candidate_count=grouped, observed=measure(data),
                  scan_minus_uniform=diffs, students=people)
    OUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
