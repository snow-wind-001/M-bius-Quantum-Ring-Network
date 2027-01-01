"""E14. Replay real E13 archives, teach new retrieval by one Boolean per transaction."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from time import perf_counter

import numpy as np

from experiments.buoy_text import ROOT, DATA, TASKS, EXAMS, SEEDS, design, registered
from experiments.harbor_online import inputs, ancestor, truth, course, TRIPLES, digest, packed
from experiments.stride_arena import draw
from mqr.studies import harbor_checkpoint, harbor_prompt
from mqr.studies.buoy_query import Library, Reader, tokenize
from mqr.studies.compose_student import sign
from mqr.studies.harbor_rule import rotation
from mqr.studies.stride_state import Encoder

PLAN = ROOT/'analysis/buoy_plan.md'
MODES = ('full','isotropic','free','both_off','linear','random')
CHECKS = (0,1,2,4,8,12,16,20,24)
CACHE = DATA/'buoy_english.npz'
BANK = {}


def cached() -> dict:
    import hashlib
    meta = json.loads((ROOT/'analysis/results/buoy_encode.json').read_text())
    h = hashlib.sha256()
    with CACHE.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    if h.hexdigest()!=meta['sha256']:
        raise ValueError('Unrecognized feature cache')
    with np.load(CACHE,allow_pickle=False) as z:
        texts, lengths, states = z['texts'].tolist(), z['lengths'], z['states']
        if (z['origin'].tolist()!=meta['origin'] or len(set(texts))!=len(lengths)
                or len(states)!=sum(lengths) or list(states.shape)!=meta['shape']):
            raise ValueError('Unaligned features')
        return dict(zip(texts,np.split(states,np.cumsum(lengths)[:-1]),strict=True))


def restore(seed: int, event: np.ndarray) -> tuple:
    parent,root = ancestor(seed,event)
    blob = (DATA/f'harbor_{seed}_64.e13').read_bytes()
    s, receipts = harbor_checkpoint.load(blob,parent,root)
    if len(s.ledger)!=64 or len(receipts)!=64*12 or s.current is not None:
        raise ValueError('Incomplete source student')
    bank = list(s.index)
    if bank!=registered(seed):
        raise ValueError('Registration list changed')
    # Bind archived prompt rows to actual learned readouts, without parsing the new request.
    prompts = harbor_prompt.bank()[0]
    rows = [prompts[key][0] for key in bank]
    codes = [s.read(key,q) for key,(_,q) in zip(bank,rows)]
    if any(code!=s.ledger[k]['code'] for k,code in zip(bank,codes)):
        raise ValueError('Unstable publication')
    return s,bank,[r[0] for r in rows],codes,digest(blob)


def prepare(seed: int, features: dict, transform=None, *, records=None,
            families: str = EXAMS, origin: int = 731000000) -> tuple:
    event, forms = inputs()
    s,bank,titles,codes,root = restore(seed,event)
    encoder = Encoder(s.parent.parent.parent,event)
    library = Library(titles,[features[t] for t in titles])
    training, panels = design(seed,bank) if records is None else (records[:-8],records[-8:])
    ids,_,rules = course(seed)
    teacher = {TRIPLES[i]:r for i,r in zip(ids,rules)}
    train, exam, layouts = [],{f:[] for f in families},set()
    for i,(pair,start,questions) in enumerate(training+panels):
        board = draw(origin+1000*(seed-SEEDS[0])+i,2*(i%6) if i<len(training) else 12+2*(i%7))
        layout = tuple(sorted(board.moves[0,:20].tolist()))
        if layout in layouts:
            raise ValueError('Reused layout')
        layouts.add(layout)
        frame = encoder.encode(board.moves)
        # The agent only receives predictions from retrieved programs.
        choices = {}
        def actions(k):
            k = int(k)
            if k not in choices:
                choices[k] = rotation(frame.bits,codes[k])
            return choices[k]
        if i<len(training):
            follow = np.stack([sign(encoder.old.book.score(frame.base,forms[0][2*(i%2)+j]))
                               for j in (0,1)],axis=1)
        for family,cell,text,target in questions:
            q = library.match(text,features[text][:,:2])
            if transform is not None:
                q = transform(q,text)
            label = truth(board.truth,teacher[pair[target]])
            answer = bank.index(pair[target])
            score = np.stack([actions(k) for k in q.indices])
            if family!='Z' and answer not in q.indices:
                raise ArithmeticError('Missing candidate')
            if i<len(training):
                train.append((q,score,start,board,follow,label,answer,text))
            else:
                if family!='Z' and len(q.indices)!=4:
                    raise ArithmeticError('Unbalanced reference')
                exam[family].append((q,answer,score,label,actions(q.cosine),text,actions(answer)))
        if i>=len(training):
            for f in families:
                if len({tuple(sorted(tokenize(t))) for name,_,t,_ in questions if name==f})!=1:
                    raise ValueError('Bag interventions unbalanced')
    old = s.parent.parent.parent
    b = old.source.book
    old_paid = (b.base.paid+b.base.follow_paid+b.paid+old.source.paid
                +sum(r['paid'] for r in old.ledger)+s.parent.parent.paid+s.parent.paid+s.paid)
    return train,exam,dict(seed=seed,source=root,paid_before=int(old_paid),size=len(bank),
                           layouts=digest(np.array(sorted(layouts),dtype='<i8').tobytes()))


def transact(reader: Reader, item: tuple) -> dict:
    q, scores, start, arena, follow, y, answer, text = item
    pick, action, row = reader.offer(q,scores,start)
    board = arena.fork()
    board.play(action)
    branch,_ = board.reply()
    second = follow[np.arange(32),branch]
    board.finish(second)
    verdict = board.feedback(y,np.arange(32)==row)
    if board.complete!=32 or board.paid!=1 or verdict!=[bool(action[row]==y[row])]:
        raise ArithmeticError('Settlement changed')
    effect = reader.settle(verdict[0])
    return dict(**effect,action=packed(action),second=packed(second),row=row,
                candidates=q.indices.tolist(),seen=scores[:,row].tolist(),choice=pick,
                correct=verdict[0],target=answer,hits=int((action==y).sum()),text=text)


def evaluate(items: list, weights: np.ndarray) -> dict:
    """Only the evaluator sees the withheld labels. Route vs action misses are separate."""
    f = np.stack([r[0].features for r in items])
    ids = np.stack([r[0].indices for r in items])
    goal = np.array([r[1] for r in items])
    p = np.array([r[2] for r in items])
    labels = np.array([r[3] for r in items])
    oracle = np.array([r[6] for r in items])
    if f.shape[:2]!=(32,4):
        raise ValueError('Require full test sets')
    sim = np.array([r[0].cosine for r in items])
    similarity = [float(np.mean(sim==goal)),float(np.mean([np.mean(r[4]==r[3]) for r in items]))]
    raw = (weights @ f.reshape(128,-1).T).reshape(len(weights),32,4)
    ix = raw.argmax(-1)
    pos = np.arange(32)
    picked = ids[pos,ix]
    hit = picked==goal
    action = p[pos,ix]
    mismatch = action!=oracle
    loss = mismatch.sum((1,2))-2*(mismatch & (oracle!=labels)).sum((1,2))
    base = int((oracle!=labels).sum())
    if not np.array_equal((action!=labels).sum((1,2)),base+loss):
        raise ArithmeticError('Invalid action attribution')
    return dict(route=hit.mean(1).tolist(),action=(action==labels).mean((1,2)).tolist(),
                four=hit.reshape(len(ix),8,4).all(2).mean(1).tolist(),
                choices=ix.astype('u1').tobytes().hex(),oracle=1-base/1024,
                regret=(loss/1024).tolist(),cosine=similarity,
                recall=float(np.mean((ids==goal[:,None]).any(1))))


def study(seed: int) -> None:
    start = perf_counter()
    train,exam,out = prepare(seed,BANK)
    out.update(plan=digest(PLAN.read_bytes()),stages={},preparation=perf_counter()-start)
    streams = {k:Reader(k) for k in MODES}
    weights = [np.zeros_like(streams['full'].w)]
    for stage,task in enumerate(TASKS):
        students = dict(streams,fresh=Reader(),reset_metric=deepcopy(streams['full']))
        students['reset_metric'].memory = []
        result = {}
        paid_rows = None
        for name,student in students.items():
            begin = perf_counter()
            records,indices = [],[]
            for j in range(25):
                if j in CHECKS:
                    indices.append(len(weights))
                    weights.append(student.w.copy())
                if j<24:
                    records.append(transact(student,train[24*stage+j]))
            ids = [(r['row'],r['seen']) for r in records]
            if paid_rows is None:
                paid_rows = ids
            if name!='random' and ids!=paid_rows:
                raise ArithmeticError('Unequal paid rows')
            if student.pending or student.clock!=(24 if name=='fresh' else (stage+1)*24):
                raise ArithmeticError('Clock drift')
            result[name] = dict(records=records,indices=indices,seconds=perf_counter()-begin,
                bytes=sum(v.nbytes for v in [student.w,*student.memory,*student.anchors])+8*len(student.values))
        out['stages'][task] = result
    out['scores'] = {task:evaluate(items,np.stack(weights)) for task,items in exam.items()}
    out['seconds'] = perf_counter()-start
    (DATA/f'buoy_{seed}.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False))
    print(seed,round(out['seconds'],2),flush=True)


def main() -> None:
    global BANK
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,choices=range(1,7),default=4)
    args = parser.parse_args()
    BANK = cached()
    import multiprocessing
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('fork')) as pool:
        list(pool.map(study,SEEDS))


if __name__=='__main__':
    main()

