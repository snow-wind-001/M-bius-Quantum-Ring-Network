"""Prospective new users after examining E25 seven-view off-policy results."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
from time import perf_counter

from experiments.shoal_engine import (
    DATA, OUT as FIRST, ROOT, SayuriGTPClient, calibrate, check, course, digest,
    discover_sayuri_paths, play, prior,
)
from mqr.studies.shoal_loop_views import PRIOR, VIEWS, load

PLAN = ROOT/'analysis/shoal_engine_seven_plan.md'
LOCK = 'b6c68d75c108c0847cff714648eee5a62fa54b4f24de2cf9b9d02614b93d20ea'
LOG = DATA/'shoal_engine_seven_games.json'
SEEDS = tuple(range(25201, 25217))


def worker(args: tuple) -> dict:
    rank, model, replay = args
    cache = json.loads(LOG.read_text())['streams'] if replay else {}
    ctx = nullcontext() if replay else SayuriGTPClient(
        *discover_sayuri_paths(), board_size=10, threads=1, playouts=1)
    keys, rows = load(), {}
    with ctx as engine:
        for seed in SEEDS[rank::2]:
            old = cache.get(str(seed))
            roles = course(seed)
            group, warm = calibrate(seed, roles[0], model, keys, engine, old['warm'] if old else None)
            students = [group[k] for k in ('joint', 'matched', 'char')]
            carry, games = None, []
            for i in range(10):
                saved = old['games']['joint'][i] if old else None
                games.append(play(seed, i, carry, roles, students, model, keys, engine, saved))
                carry = games[-1]['history'][8]
            rows[str(seed)] = dict(roles=roles, warm=warm, games={'joint':games})
            print(seed, flush=True)
    return rows


def main() -> None:
    check(digest(PLAN)==LOCK, 'plan changed')
    start = perf_counter()
    model, key = prior()
    replay = LOG.exists()
    streams = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for block in pool.map(worker, [(i, model, replay) for i in (0, 1)]):
            streams.update(block)
    data = dict(plan=LOCK, primary=digest(FIRST), streams=streams, proxy=key,
                new=digest(VIEWS), old=digest(PRIOR))
    if replay:
        logged = json.loads(LOG.read_text())
        logged.pop('seconds')
        check(logged == json.loads(json.dumps(data)), 'live replay')
    else:
        data['seconds'] = perf_counter()-start
        LOG.write_text(json.dumps(data, allow_nan=False, separators=(',', ':'))+'\n')
    print('done', perf_counter()-start)


if __name__ == '__main__':
    main()
