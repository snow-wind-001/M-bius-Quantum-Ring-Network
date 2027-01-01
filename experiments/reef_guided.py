"""E29D. Offer a distinct reviewed variation without changing the actual move menu."""
from hashlib import sha256
from pathlib import Path
import random
from unittest.mock import patch

from experiments import reef_stream as parent
from mqr.studies.reef_guided import ARMS, Guided

study,UNSEEN,schedule = parent.study,parent.UNSEEN,parent.schedule
SEEDS = range(29401,29433)
PAPER = 2913000
FILE = study.OUT/'reef_guided.json'
base = study.base


def inputs() -> dict:
    h = parent.inputs()
    for p in (Path(__file__).resolve(),study.ROOT/'analysis/reef_guided_plan.md',
              study.ROOT/'mqr/studies/reef_guided.py'):
        h[str(p.relative_to(study.ROOT))] = sha256(p.read_bytes()).hexdigest()
    return h


def game(s: Guided, row, rng: random.Random, trace: list, events: list) -> int:
    """Commit actual action and review before either player moves."""
    b = base.prefix(rng)
    s.open()
    for p in b.move_history:
        s.push(p)
    events.extend(b.move_history)
    extra = random.Random(291300000+sum((i+1)*p for i,p in enumerate(b.move_history)))
    hits = 0
    for _ in range(16):
        pair = tuple(base.menu(b,rng,2))
        a,pay = s.request(b,pair,extra,base.menu)
        if pay:
            question,answer,j = s.review
            assert all(b.is_legal(p) for p in question) and question[0]!=question[1]
        b.play(pair[a])
        s.push(pair[a])
        white = base.menu(b,rng,1)[0]
        b.play(white)
        s.push(white)
        y = base.judge(b.move_history[:-2],pair,row.code)
        hits += a==y
        if pay:
            label = base.judge(b.move_history[:-2],question,row.code)
            s.settle(label==answer)
            assert s.mask & (1<<row.code)
            trace.append(s.guess.best)
            events.extend((*question,answer,j,label))
        else:
            s.settle(None)
        events.extend((*pair,a,int(pay),white,y))
    b.play(100)
    b.play(100)
    assert b.game_over
    return hits


def run(job: tuple) -> tuple:
    seed,arm = job
    with patch.object(study,'game',game):
        row = study.run_stream(seed,arm,Guided(arm),*schedule(seed),parent.cues(),UNSEEN)
    return seed,arm,row


if __name__=='__main__':
    study.collect(FILE,inputs(),PAPER,SEEDS,ARMS,run,inputs,(('guided','queue'),))
