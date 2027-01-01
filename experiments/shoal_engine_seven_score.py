"""Score the new prospective seven-view group on the fixed questions."""
import json

import numpy as np

from experiments.shoal_engine_score import aggregate, exams, trace
from experiments.shoal_engine_seven import (
    DATA, FIRST, LOCK, LOG, PRIOR, SEEDS, VIEWS, check, digest, load,
)
from mqr.studies.shoal_loop import TEXTS

OUT = DATA/'shoal_engine_seven.json'


def main() -> None:
    first, data = json.loads(FIRST.read_text()), json.loads(LOG.read_text())
    check(data['plan']==LOCK and digest(FIRST)==data['primary'] and digest(PRIOR)==data['old']
          and digest(VIEWS)==data['new'] and first['proxy']==data['proxy'], 'changed inputs')
    panel, seen = exams(first)
    for stream in first['streams'].values():
        seen.update(tuple(w['history']) for w in stream['warm'])
        for games in stream['games'].values():
            for game in games:
                seen.update(tuple(game['history'][:k]) for k in (8, 16, 32, 48))
    streams = [data['streams'][str(k)] for k in SEEDS]
    games = [g for s in streams for g in s['games']['joint']]
    fresh = {tuple(g['history'][:k]) for g in games for k in (8, 16, 32, 48)}
    fresh.update(tuple(w['history']) for s in streams for w in s['warm'])
    warm = sum(len(s['warm']) for s in streams)
    check(not seen & fresh and len(fresh)==640+warm and len(games)==160, 'repeated game')
    output = dict(source=digest(LOG), warm=warm, calls=640+warm, games=len(games),
                  wins=sum(g['score'] > 0 for g in games), area=np.mean([g['score'] for g in games]),
                  max_drift=max(g['drift'] for g in games))
    keys = load()
    for name in ('old', 'fresh'):
        phrases = None if name=='old' else tuple(
            row[j:j+2] for row in TEXTS[:8] for j in range(0, 8, 2))
        actors = {}
        for arm in ('joint', 'matched', 'char'):
            results = [trace(s, arm, keys, phrases) for s in streams]
            actors[arm] = {k:np.stack([s[k] for s in results]) for k in results[0]}
        groups, _ = aggregate(streams, actors, panel)
        output[name] = groups
        output['live'] = int(actors['joint']['cost'].sum())
        output['revisit'] = float(actors['joint']['review'].mean())
        for k in ('structured', 'unrelated', 'everyone', 'random_menu'):
            x = groups[k]['joint']
            print(name, k, x['n80'], x['hit'], x['end_hit'], x['values']['exam'])
    print(warm, output['live'])
    OUT.write_text(json.dumps(output, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
