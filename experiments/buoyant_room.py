"""Exercise the same tutor with a live GTP opponent and replayable event journals."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from experiments.buoyant_live import Source, Tutor
from experiments.buoyant_study import OUT, ROOT, schedule, verdict
from mqr.go import GoBoard
from mqr.sayuri import discover_sayuri_paths

SEED = 27801
PLAN = ROOT/'analysis/buoyant_live_plan.md'
OUTPUT = OUT/'buoyant_room.json'
MODES = ('guard', 'local', 'resolved')


def run(mode: str, archive: dict | None) -> dict:
    s = Tutor(SEED, mode)
    source = Source('cpu') if archive is None else None
    rows = []
    try:
        for i, item in enumerate(schedule(SEED)[0]):
            used = s.paid
            games = []
            for g in range(2):
                records = []
                for j in range(16):
                    if archive is None:
                        e = dict(op='play')
                        if not j and not g:
                            e.update(text=list(item.text), signal='auto')
                    else:
                        e = archive['courses'][i]['games'][g]['actions'][j].copy()
                    s.apply(e, source)
                    records.append(e)
                hist = s.board.move_history
                assert s.board.game_over and hist[-2:] == [100, 100] and len(hist) == 66
                games.append(dict(history=hist, actions=records, width=s.trial.ring.width,
                                  margin=s.board.score()['margin_black']))
                if not g:
                    s.apply(dict(op='next'))
            s.apply(dict(op='accept'))
            rows.append(dict(games=games, paid=s.paid-used, locked=len(s.school.labels), kind=item.kind))
            if archive is None and i % 10 == 9:
                print(mode, i+1, s.paid, flush=True)
    finally:
        if source is not None:
            source.close()
    assert s.total == 1920 and s.number == 120
    return dict(courses=rows, state=s.state(), labels=s.school.labels,
                domains=s.school.domain, edges=[(list(k), v) for k, v in s.school.edges.items()])


def grade(data: dict) -> dict:
    """Read only once all purchases in the stream have finished."""
    hits = ties = tie_hits = charges = 0
    prices = [0]*4
    for i, item in enumerate(schedule(SEED)[0]):
        row = data['courses'][i]
        prices[item.stage] += row['paid']
        for g in row['games']:
            b = GoBoard(10)
            for t in g['history'][:32]:
                b.play(t)
            for e in g['actions']:
                b.play(e['action'])
                b.play(e['reply'])
                if e['ask']:
                    charges += 1
                assert ('verdict' in e) == e['ask']
            b.play(100)
            b.play(100)
            assert b.move_history == g['history'] and b.score()['margin_black'] == g['margin']
    assert charges == data['state']['paid']
    # Recreate the menus from the same episode seeds with no teacher feedback to any student.
    import random
    from experiments.buoyant_study import prefix, menu
    for r, item in enumerate(schedule(SEED)[0]):
        for k, game in enumerate(data['courses'][r]['games']):
            rng = random.Random(SEED*10000 + 2*r + k)
            b = prefix(rng)
            for e in game['actions']:
                pair = tuple(menu(b, rng, 2))
                y, tie = verdict(b, pair, item.code)
                ok = e['action'] == pair[y]
                assert e['action'] in pair and (not e['ask'] or ok == e['verdict'])
                hits += ok
                ties += tie
                tie_hits += tie and ok
                b.play(e['action'])
                b.play(e['reply'])
    return dict(hits=hits, ties=ties, tie_hits=tie_hits, purchases=charges, stages=prices)


def collect(mode: str) -> tuple:
    start = perf_counter()
    data = run(mode, None)
    elapsed = perf_counter()-start
    assert data == run(mode, data)
    return mode, dict(data=data, elapsed=elapsed, grades=grade(data))


def main() -> None:
    if OUTPUT.exists():
        data = json.loads(OUTPUT.read_text())
        for name in MODES:
            saved = data['arms'][name]
            fresh = run(name, saved['data'])
            assert json.loads(json.dumps(fresh)) == saved['data'] and grade(fresh) == saved['grades']
        print('live replay OK')
        return
    h = {str(p.resolve().relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
         for p in (Path(__file__), PLAN, ROOT/'experiments/buoyant_live.py',
                   ROOT/'mqr/studies/buoyant_guard.py', ROOT/'mqr/studies/buoyant_agent.py')}
    engine = [sha256(p.read_bytes()).hexdigest() for p in discover_sayuri_paths()]
    with ProcessPoolExecutor(max_workers=3) as pool:
        arms = dict(pool.map(collect, MODES))
    OUTPUT.write_text(json.dumps(dict(inputs=h, engine=engine, arms=arms),
                                 ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
