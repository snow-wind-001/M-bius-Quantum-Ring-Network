"""Post-hoc tests on old courses retaining two phrases and substituting one."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np

from analysis.sail_summary import paired
from experiments.buoyant_guard import SEEDS, OUT, PROGRAMS, ROOT, extra, play, rotated, schedule, Grounded

ARMS = ('guard', 'resolved', 'kernel', 'residual', 'local')
PLAN = ROOT/'analysis/buoyant_mix_plan.md'


def run(job: tuple) -> tuple:
    seed, name, scores, digest = job
    keys = rotated()
    rows, held = schedule(seed)
    train = [tuple(keys[t] for t in row.text) for row in rows]
    added = extra()
    tests = {'old': [], 'held': [], 'extra': []}
    for i, row in enumerate(rows[:12]):
        tests['old'].append((row.code, train[i]))
        for j in range(2):
            x = held[2*i+j]
            assert x.code == row.code
            for kind, q in [('held', tuple(keys[t] for t in x.text)), ('extra', added[2*row.code+j])]:
                for role in range(3):
                    tests[kind].append((row.code, train[i][:role]+q[role:role+1]+train[i][role+1:]))
    check = sha256()
    agent = Grounded(name)
    panels = {key: [] for key in tests}
    for i, row in enumerate(rows):
        agent.begin(train[i])
        for g in range(2):
            game = play(agent, row.code, seed*500+2*i+g)[0]
            game.pop('width')
            check.update(json.dumps(game, separators=(',', ':')).encode())
        agent.finish()
        if i % 15 == 14:
            for kind, items in tests.items():
                panels[kind].append([int(scores[c, agent.infer(q)[0]].min() >= .8) for c, q in items])
    assert digest == check.hexdigest()
    return str(seed), name, panels


def main() -> None:
    path = OUT/'buoyant_guard.json'
    raw = json.loads(path.read_text())
    grid = np.asarray(raw['scores'])
    tasks = [(s, n, grid, raw['rows'][str(s)][n]['digest']) for s in SEEDS for n in ARMS]
    records = {str(s): {} for s in SEEDS}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for seed, name, panels in pool.map(run, tasks):
            records[seed][name] = panels
    summary = {}
    for name in ARMS:
        summary[name] = {}
        for group in ('old', 'held', 'extra'):
            v = np.array([a[name][group] for a in records.values()], dtype=bool)
            p = v.mean(2)
            summary[name][group] = dict(start=paired(p[:, 0]), end=paired(p[:, -1]),
                loss=paired(p[:, 0]-p.min(1)), lost=int((v[:, 0] & ~v.all(1)).sum()),
                base=int(v[:, 0].sum()), final_by_role=[] if group == 'old' else
                v[:, -1].reshape(-1, 3).mean(0).tolist())
    labels = [{} for _ in range(3)]
    for i, q in enumerate(extra()):
        for j, cue in enumerate(q):
            labels[j][PROGRAMS[i//2][j], i%2] = int(cue.options.argmax())
    hits = [sum(y == k for (k, _), y in row.items()) for row in labels]
    counts = [len(row) for row in labels]
    assert counts == [12, 4, 8]
    for name in ARMS:
        print(name, [(k, round(v['end'][0], 4), v['lost'], v['base']) for k, v in summary[name].items()])
    print(hits, counts)
    (OUT/'buoyant_mix.json').write_text(json.dumps(dict(source=sha256(path.read_bytes()).hexdigest(),
        plan=sha256(PLAN.read_bytes()).hexdigest(), labels=hits, counts=counts,
        records=records, summary=summary), separators=(',', ':'), allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
