"""Check signed margin derivatives against a separate sequential implementation.

From the project root use PYTHONPATH=. python3 docs/manuscript/artifact/check_jacobian.py
or run python3 check_jacobian.py from the extracted review package.
"""
import cmath
import json
import math

import torch

from experiments.go22_functions import Lesson, prepare, train


def decode(events: list[int], theta: float) -> list[float]:
    """Rotate three complex coordinates at each of six writes and apply F transpose."""
    omega = [j * math.pi / 6 for j in (1, 3, 5)]
    state = []
    for angle in omega:
        q, h = cmath.exp(1j * (angle + theta)), 0j
        for event in events:
            h = q * h + event / math.sqrt(3)
        state.append(h)
    return [sum((z * cmath.exp(-1j * k * w)).real for z, w in zip(state, omega))
            / math.sqrt(3) for k in range(5, -1, -1)]


def margins(params: list[float], examples: list, shared: bool) -> torch.Tensor:
    """Independent hybrid decision with C reversal, D mixing and two readouts."""
    offsets = params[100:]
    sine, cosine = math.sin(math.pi / 12), math.cos(math.pi / 12)
    result = []
    for (x, y), key, target in examples:
        score = params[key]
        for i, gain in enumerate((sine, cosine) if key == 3 else (1.,)):
            slot = 0 if shared else 2 * i
            v, w = decode(x, offsets[slot]), decode(y, offsets[slot + 1])
            features = v + w + [a * b for a in v for b in w]
            score += gain * sum(params[4 + 48 * i + j] * z for j, z in enumerate(features))
        result.append(target * (-score if key == 2 else score))
    return torch.tensor(result, dtype=torch.float64)


def check(data: dict, shared: bool, eps: float = 1e-6) -> dict:
    """Compare all continuous coordinates on 16 anchors and 16 held-out examples."""
    _, model, guard, _ = train("linked", data, balanced=True, polarity=True, shared_memory=shared)
    assert model.routes == [0, 0, 0, 1] and model.polarity == [1, 1, -1, 1]
    assert model.theta.abs().min() > 0 and len(guard.view) == 16
    sample = Lesson.join([Lesson(guard.view, guard.y)] +
                         [item.select(slice(4)) for item in data["sealed"]])
    view, labels = sample.view, sample.labels
    examples = list(zip(view.signs.tolist(), view.keys.tolist(), labels.tolist()))
    logits, jac, _ = model.evaluate(view, jac=True)
    params = model.vector().tolist()
    actual = labels[:, None] * jac
    expected = margins(params, examples, shared)
    numerical = torch.zeros_like(actual)
    for i, value in enumerate(params):
        params[i] = value + eps
        plus = margins(params, examples, shared)
        params[i] = value - eps
        minus = margins(params, examples, shared)
        params[i] = value
        numerical[:, i] = (plus - minus) / (2 * eps)
    torch.testing.assert_close(labels * logits, expected, atol=1e-12, rtol=0)
    torch.testing.assert_close(actual, numerical, atol=1e-8, rtol=0)
    # The fitted base reads only the second sign of region one. Its private
    # region-two angle is therefore invisible even at a nonzero offset.
    active = [{i: w for i, w in enumerate(row) if w} for row in model.weights.tolist()]
    assert [list(row) for row in active] == [[1], [42]]
    sensitivity = actual[:, 100:].abs().amax(0)
    assert (sensitivity > 1e-5).tolist() == ([True, True] if shared else [True, False, True, True])
    return dict(shape=list(actual.shape), step=eps, angles=model.theta.tolist(),
                nonzero_weights_zero_based=active, max_abs_angle_gradient=sensitivity.tolist(),
                max_margin_error=float((labels * logits - expected).abs().max()),
                max_jacobian_error=float((actual - numerical).abs().max()),
                max_angle_error=float((actual - numerical)[:, 100:].abs().max()))


if __name__ == "__main__":
    torch.set_num_threads(1)
    stream = prepare(10401, audit=False, hybrid=True)
    print(json.dumps(dict(seed=10401, private=check(stream, False), shared=check(stream, True)),
                     indent=2))
