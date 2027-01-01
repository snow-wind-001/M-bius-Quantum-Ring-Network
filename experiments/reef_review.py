"""Audit the deployed teacher interface against Sayuri or its recorded white actions."""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from experiments import reef_room as prior
from experiments.reef_classroom import Tutor, base
from experiments.reef_guided import inputs
from mqr.sayuri import discover_sayuri_paths
from mqr.studies.reef_review import feasible

FILE = prior.base.OUT/'reef_review.json'


def exercise(archive: list | None=None, signal: str='guide') -> dict:
    t = Tutor(prior.SEED)
    source = None if archive else base.Source('cpu')
    log,receipts = [],[]
    other = 0

    def send(e):
        if archive:
            saved = archive[len(receipts)].copy()
            assert all(saved[k]==v for k,v in e.items())
            if e['op']=='play' and signal=='teach':
                saved['review'] = e.get('review')
            e = saved
        if archive and signal=='teach' and e['op']=='play':
            # Reconstruct the legacy event's missing review fields via a recorded white reply.
            expected = (e['black'],e['ask'])
            class Reply:
                def reply(self, board):
                    return e['white']
            t.apply(e,Reply())
            assert (e['black'],e['ask'])==expected
        else:
            t.apply(e,source)
        receipts.append(e)
    try:
        for i,r in enumerate(prior.schedule(prior.SEED)[0]):
            paid,hits = t.paid,0
            for j in range(2):
                for k in range(16):
                    e = dict(op='play')
                    if not j and not k:
                        e.update(text=[r.u,r.v,r.text],signal=signal)
                    send(e)
                    pre = t.board.move_history[:32+2*k]
                    v = t.last
                    hits += prior.base.judge(pre,v['real'],r.code)==v['played']
                    assert pre==t.board.move_history[:len(pre)] and t.board.move_history[len(pre)]==v['real'][v['played']]
                    if t.trial.pending:
                        other += set(v['pair'])!=set(v['real'])
                        y = prior.base.judge(pre,v['pair'],r.code)
                        send(dict(op='mark',correct=bool(y==v['a'])))
                assert t.board.game_over and t.board.move_history[-2:]==[100,100]
                if not j:
                    send(dict(op='next'))
            assert t.complete() and t.trial.mask & (1<<r.code)
            log.append(dict(i=i,hits=hits,paid=t.paid-paid,exact=t.trial.guess.best==r.code,
                            unique=t.trial.mask.bit_count()==1))
            send(dict(op='accept' if t.trial.paid else 'discard'))
            assert feasible(t.school)
            if source and i%10==9:
                print(i+1,t.paid,other,flush=True)
    finally:
        if source:
            source.close()
    assert t.games==182 and t.paid==sum(r['op']=='mark' for r in receipts)
    if archive:
        assert len(archive)==len(receipts)
    return dict(ledger=log,receipt=receipts,actions=t.total,hits=sum(e['hits'] for e in log),
                paid=t.paid,other=other,bytes=t.school.payload())


def main() -> None:
    h = inputs()
    for p in (Path(__file__).resolve(),prior.base.ROOT/'analysis/reef_review_plan.md',
              prior.base.ROOT/'mqr/studies/reef_review.py',
              *[prior.base.ROOT/'experiments'/f'reef_{n}.py' for n in ('room','live','classroom')]):
        h[str(p.relative_to(prior.base.ROOT))] = sha256(p.read_bytes()).hexdigest()
    engine = [sha256(p.read_bytes()).hexdigest() for p in discover_sayuri_paths()]
    if FILE.exists():
        old = json.loads(FILE.read_bytes())
        assert old['inputs']==h and old['engine']==engine
        raw = old['row']
    else:
        start = perf_counter()
        raw = exercise()
        FILE.write_text(json.dumps(dict(inputs=h,engine=engine,seconds=perf_counter()-start,row=raw),
                                   ensure_ascii=False,separators=(',',':'))+'\n')
    assert json.loads(json.dumps(exercise(raw['receipt'])))==raw
    print('182 guided games replayed',raw['paid'],raw['hits'],raw['other'])
    if prior.FILE.exists():
        prev = json.loads(prior.FILE.read_bytes())['data']['stream']['row']
        result = exercise(prev['visits'],'teach')
        for a,b in zip(result['ledger'],prev['ledger'],strict=True):
            assert all(a[k]==b[k] for k in ('i','hits','paid','exact'))
        print('182 passive games matched in classroom')


if __name__=='__main__':
    main()
