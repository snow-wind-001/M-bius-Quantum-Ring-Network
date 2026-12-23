"""Run from the experiment root. No trained files or external data required."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from experiments.go22_functions import LINK, View, prepare, train


def dictionary(x):
    """Singletons followed by all cross-region pairs. No access to the key."""
    return torch.cat([x.flatten(1), (x[:, 0, :, None] * x[:, 1, None, :]).flatten(1)], 1)


def identify(x, y):
    """Pick the first perfect signed correlation. Singletons precede products."""
    corr = dictionary(x).T @ y
    i = int(corr.abs().argmax())
    assert abs(float(corr[i])) == len(y)
    return i, int(corr[i].sign())


def predict(x, rule):
    i, sign = rule
    return sign * dictionary(x)[:, i]


def paired(x):
    x = x.reshape(-1, 4)
    return [float(g.double().mean()) for g in
            (x[:, :2] & x[:, 2:], x.reshape(-1, 2).all(1))]


def select(data):
    """Commit the full window before inferring rules from its first quartet."""
    rules = {}
    for prior in data["prior"]:
        for k in (0, 1):
            rows = prior.view.keys == k
            rules[k] = identify(prior.view.signs[rows][:4], prior.labels[rows][:4])
    assert rules[0] == rules[1]
    correct, used, scores = [], 0, []
    for phase in data["stream"]:
        for batch in phase["windows"]:
            k = int(batch.view.keys[0])
            output = predict(batch.view.signs, rules.get(k, rules[0]))
            correct.append(int((output == batch.labels).sum()))
            if k not in rules:
                rules[k] = identify(batch.view.signs[:4], batch.labels[:4])
                used += 4
            scores.append([float((predict(p.view.signs, rules.get(i, rules[0]))
                                  == p.labels).double().mean())
                           for i, p in enumerate(data["sealed"])])
            assert all(scores[-1][j] == 1 for j in rules)
    return dict(hits=sum(correct), queried_signs_used=used, first_error_counts=[16-i for i in correct if i<16],
                final=scores[-1], rules=rules)


def threshold_check(data):
    """Re-evaluate the single-score control on common canonical inputs."""
    raw, model, _, _ = train("guard", data, balanced=True, angle=LINK, polarity=True)
    d = data["sealed"][3]
    v = d.view
    alt = View(v.signs, v.ages, v.keys * 0)
    ya = v.signs[:, 0, 1]
    assert torch.equal(d.labels, v.signs[:, 0, 5] * v.signs[:, 1, 0])
    assert (ya.reshape(-1, 4) == ya[::4,None]).all()
    orient = lambda z, k: (2 * z.long() - 1) * model.polarity[k]
    a = orient(model.evaluate(alt)[0] > 0, 0)
    b = orient(model.evaluate(v)[0] > 0, 3)
    ya, yd = ya * model.polarity[0], d.labels * model.polarity[3]
    assert bool((a <= b).all()) or bool((a >= b).all())
    # Compare half-lines using the actual tie convention, even on a constant panel.
    threshold_a = (-float(model.bias[0]), int(model.polarity[0] > 0))
    threshold_d = (-float(model.bias[3]), int(model.polarity[3] > 0))
    force = 1 if threshold_a >= threshold_d else -1
    assert ((a != force) | (b == force)).all()
    error = float((a != ya).double().mean())
    q = float((ya != force).double().mean())
    success = paired(b == yd)
    assert all(s <= q + 2*error for s in success)
    return dict(q=q, error_a=error, pair_d=success, bound=min(1, q + 2*error),
                original_a=raw["stages"][-1]["A"]["accuracy"])


def run():
    torch.set_num_threads(1)
    rows = {}
    for seed in range(10401, 10432, 2):
        hybrid = prepare(seed, audit=False, hybrid=True)
        opposite = prepare(seed, audit=False, reverse=True)
        rows[seed] = dict(hybrid=select(hybrid), opposite=select(opposite),
                          threshold=threshold_check(hybrid))
    return rows


if __name__ == "__main__":
    evidence = run()
    Path(__file__).with_suffix(".json").write_text(json.dumps(evidence, indent=2) + "\n")
    for task in ("hybrid","opposite"):
        print(task, [r[task]["hits"] for r in evidence.values()])
