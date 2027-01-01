"""End-to-end GTP exercise of the web classroom. Keep private human sessions separate."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from experiments.reef_live import Tutor as Classroom, Source
from experiments.reef_stream import schedule, inputs
from experiments.reef_study import base
from mqr.sayuri import discover_sayuri_paths

SEED = 29801
FILE = base.OUT/'reef_room.json'
ARMS = ('stream','frozen','late_stream')


def run(arm: str, trace: dict | None = None) -> dict:
    t = Classroom(SEED,arm)
    source = None if trace else Source('cpu')
    if arm=='late_stream':
        t.games = 20
    visits, cursor = [], 0
    def send(e):
        nonlocal cursor
        if trace:
            saved = trace['visits'][cursor].copy()
            assert all(e[k]==saved[k] for k in e)
            e = saved
        t.apply(e,source)
        visits.append(e)
        cursor += 1
    rows = []
    try:
        for i,r in enumerate(schedule(SEED)[0]):
            if arm=='late_stream' and i<10:
                continue
            start = t.paid
            boards = []
            hits = 0
            for j in range(2):
                for h in range(16):
                    op = dict(op='play')
                    if not j and not h:
                        op.update(text=[r.u,r.v,r.text],signal='teach')
                    send(op)
                    assert len(t.board.move_history)==34+2*h+2*(h==15)
                    # Score after black and white, omitting this move pair and any final passes.
                    y = base.judge(t.board.move_history[:32+2*h],t.last['pair'],r.code)
                    ok = y==t.last['a']
                    hits += ok
                    if t.trial.pending:
                        send(dict(op='mark',correct=ok))
                assert t.board.game_over and t.board.move_history[-2:]==[100,100]
                boards.append((t.board.move_history,t.last['margin']))
                if not j:
                    send(dict(op='next'))
            assert t.complete() and t.trial.mask & (1<<r.code)
            good = t.trial.guess.best==r.code
            send(dict(op='accept' if t.trial.paid else 'discard'))
            rows.append(dict(i=i,first=t.first,paid=t.paid-start,hits=hits,boards=boards,exact=good))
            if source and i%10==9:
                print(arm,i+1,t.total,t.paid,flush=True)
    finally:
        if source:
            source.close()
    assert t.games==182 and t.paid==sum(e['op']=='mark' for e in visits)
    return dict(state=t.state(),visits=visits,ledger=rows)


def collect(arm: str) -> tuple:
    start = perf_counter()
    row = run(arm)
    seconds = perf_counter()-start
    assert run(arm,row)==row
    return arm,dict(row=row,seconds=seconds)


def main() -> None:
    h = inputs()
    for path in (Path(__file__),base.ROOT/'experiments/reef_live.py',base.ROOT/'analysis/reef_room_plan.md'):
        h[str(path.resolve().relative_to(base.ROOT))] = sha256(path.read_bytes()).hexdigest()
    engine = [sha256(p.read_bytes()).hexdigest() for p in discover_sayuri_paths()]
    if FILE.exists():
        raw = json.loads(FILE.read_text())
        assert h==raw['inputs'] and engine==raw['engine']
        for a in ARMS:
            old = raw['data'][a]['row']
            assert json.loads(json.dumps(run(a,old)))==old
        print('526 classroom games replayed')
        return
    with ProcessPoolExecutor(max_workers=2) as pool:
        data = dict(pool.map(collect,ARMS))
    FILE.write_text(json.dumps(dict(inputs=h,engine=engine,data=data),
                               separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
