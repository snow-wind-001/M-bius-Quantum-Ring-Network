"""Exercise the full tutoring loop with an independent process as White, and a scripted teacher."""
from concurrent.futures import ProcessPoolExecutor
import json
import random
from time import perf_counter


from experiments.fjord_live import Classroom, Tutor
from experiments.fjord_confirm import lifecycle
from experiments.estuary_study import TEXT, ROOT, DATA, PAIRS, digest
from experiments.keel_live import canonical
from experiments.keel_play import closest
from mqr.sayuri import discover_sayuri_paths

PLAN = ROOT/'analysis/fjord_room_plan.md'
OUT = DATA/'fjord_room.json'


def tasks(seed: int) -> tuple:
    r = random.Random(4347*seed)
    names = r.sample(list(json.loads(TEXT.read_text())['keys']),12)
    base = [r.sample(range(8),8) for _ in range(4)]
    maps = base+[[base[j][a] for a in base[i]] for i,j in r.sample([(i,j)
                 for i in range(4) for j in range(4) if i!=j],8)]
    sequence = [i for i in range(4) for _ in range(2)]
    for start in (4,8):
        sequence.extend(range(start,start+4))
        sequence.extend(r.sample(range(start,start+4),4))
    sequence.extend(r.sample(range(4),4))
    return [(w,r.choice(PAIRS),r.randrange(2),target) for w,target in zip(names,maps)],sequence


def student(seed: int, mode: str) -> Tutor:
    p = Tutor(seed)
    p.model.mode = mode
    return p


def check(seed: int, mode: str, records: list, expected: dict) -> Tutor:
    p = student(seed,mode)
    for command in records:
        p.apply(command)
    if canonical(p.state())!=canonical(expected):
        raise ValueError('Offline replay mismatch')
    return p


def run(spec: tuple, existing: list | None = None) -> tuple:
    seed,mode = spec
    book,order = tasks(seed)
    start = perf_counter()
    source = Classroom('cpu')
    p = student(seed,mode)
    scores,events = [],[]
    def call(body):
        if existing is not None:
            row = existing[len(events)]
            if any(row[k]!=v for k,v in body.items()):
                raise AssertionError('Unexpected action')
            body = row
        p.apply(body,source if existing is None else None)
        events.append(body)
    try:
        for j,i in enumerate(order):
            if j:
                call(dict(op='next'))
            w,pair,far,rule = book[i]
            before = p.model.paid
            flips = random.Random(55000*seed+j)
            hits = alt = 0
            for turn in range(16):
                call(dict(op='play',signal=w,text=pair[far]))
                coin = flips.random()<.06
                if p.model.pending:
                    q = p.previous
                    target = closest(q['history'],q['pair'],rule[q['index']-1])^far
                    call(dict(op='mark',correct=bool((q['move']==q['pair'][target])^coin)))
                q = p.quiz
                correct = q['pair'][closest(q['history'],q['pair'],rule[q['index']-1])^far]
                hits += int(q['move']==correct)
                alt += int(q['shadow']==correct)
            if not p.board.game_over or len(p.board.move_history)!=74:
                raise AssertionError('Incomplete match')
            scores.append(dict(lesson=i,paid=p.model.paid-before,hits=hits,shadow=alt,
                               state='registered' if p.model.committed else 'trial',
                               closed=p.model.offers,white=p.calls))
            if j==11:
                p = check(seed,mode,events,p.state())
            if existing is None:
                print(spec,j,round(perf_counter()-start,1),flush=True)
    finally:
        source.close()
    p = check(seed,mode,events,p.state())
    if p.calls!=32*len(order) or p.model.paid!=sum(t['paid'] for t in scores):
        raise AssertionError('Mismatched bills')
    return str(seed)+'_'+mode,dict(games=scores,events=events,paid=p.model.paid,
                                 counts=lifecycle(p.model),seconds=perf_counter()-start)


def main() -> None:
    specs = [(s,m) for s in (22401,22402) for m in ('joint','local')]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = dict(pool.map(run,specs))
    data = dict(plan=digest(PLAN),text=digest(TEXT),
                engine=[digest(p) for p in discover_sayuri_paths()],rows=rows)
    OUT.write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
