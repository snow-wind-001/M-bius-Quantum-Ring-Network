"""Teach new paraphrases using only requested feedback, then measure a different phrasing."""
from __future__ import annotations

import argparse
import copy
import json

import numpy as np

from experiments.compose_online import ROOT, FORMS, Arena, Turn, benchmark, curriculum, inputs, play, sample
from mqr.studies.compose_alias import Teaching
from mqr.studies.compose_portable import Portable


def trial(seed: int) -> dict:
    event, forms = inputs()
    tasks, batches, _, terminal = sample(seed, 'cross', event)
    s = Portable(seed=seed)
    for i, ((r, axis), episodes) in enumerate(zip(tasks, batches)):
        s.policy = 'full' if i < 4 else 'active'
        s.begin()
        for j, ep in enumerate(episodes):
            play(s, event, ep, r, axis, forms[FORMS[j % 4]][r], forms)
        s.publish()
    order = np.random.default_rng([seed, 7889]).permutation(12)
    arena = Arena(seed+30000, event)
    fresh = [arena.draw(14+4*(j % 5)) for j in range(12)]
    # A new random seed is insufficient to rule out coincident layouts; check explicitly.
    old = {tuple(sorted(row)) for row in terminal[0]}
    old.update(tuple(sorted(row)) for stage in batches for ep in stage for row in ep.moves[:, :4])
    while any(tuple(sorted(row)) in old for ep in fresh for row in ep.moves[:, :4]):
        fresh = [arena.draw(14+4*(j % 5)) for j in range(12)]
    result = {}
    for name in ('zero', 'separate', 'random', 'all'):
        model = copy.deepcopy(s)
        book = Teaching(model)
        logs = []
        if name != 'zero':
            for ep, idx in zip(fresh, order):
                r = tasks[int(idx)+4][0]
                turn = Turn(ep)
                item = book.propose(ep.states[model.search.selected], forms[6][r],
                                    16 if name == 'all' else 8, shuffle=name == 'random')
                turn.play(item.choice)
                observed, _ = turn.feedback(r, item.mask)
                audit = book.settle(observed)
                audit.update(rule=r, actions=item.choice.tolist(), targets=observed.tolist())
                logs.append(audit)
        end = benchmark(model, terminal, forms, tasks, (0, 6, 7))
        scores = np.asarray(end)[4:, :, 1]
        result[name] = dict(logs=logs, end=end, paid=model.follow_paid-s.follow_paid,
                            bound=sum(t['status']=='bound' for t in logs),
                            standard=float(scores[:, 0].mean()), seen=float(scores[:, 1].mean()),
                            unseen=float(scores[:, 2].mean()), joint=int(scores[:, 1].min() >= .8),
                            cost=model.cost())
        if any(a[0] != b[0] for a, b in zip(end, result['zero']['end'])):
            raise RuntimeError('Standard prompts drifted')
    return dict(seed=seed, result=result)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    seed = parser.parse_args().seed
    out = ROOT/'.external'/f'compose_alias_{seed}.json'
    out.write_text(json.dumps(trial(seed), allow_nan=False, separators=(',', ':')))


if __name__ == '__main__':
    main()
