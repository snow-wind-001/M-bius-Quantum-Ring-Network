"""E28 audit of empirical lookup ceilings, orientation and terminal snapshots."""

from __future__ import annotations

import json

import numpy as np

from experiments.dune_engine_continuous import paid
from experiments.dune_engine_diagnostics import ceiling
from experiments.dune_engine_score import DATA, TEXTFILE, Exam, Pairing, first, second, digest
from mqr.studies.dune_engine import Delay, GoBoard, Ranker, public_scores, require, signs
from mqr.studies.dune_engine_pretrain import Head


def envelope(x: np.ndarray, y: np.ndarray) -> dict:
    """Binary table and odd table optima. y contains -1 for measured ties."""
    m = y >= 0
    a = x[m]
    b = y[m]
    require(np.all(a[:, 0] != 0), 'canonical orientation')
    orientation = np.sign(a[:, 0])
    r = dict(
        ordered=ceiling(a, b),
        antisymmetric=ceiling(a * orientation[:, None], np.where(orientation > 0, b, 1 - b)),
    )
    for group in r.values():
        group.update(
            strict_rate=group['attainable'] / len(b),
            half_rate=(group['attainable'] + 0.5 * int(sum(~m))) / len(y),
        )
    return r


def check_panels(panel: dict) -> tuple:
    ordered, reversed_rows = [], []
    for row in panel.values():
        b, d = GoBoard(10), Delay(8)
        for a in row['history']:
            b.play(a)
            d.push(a)
        direct = public_scores(b, d, row['pair'])
        reverse = public_scores(b, d, row['pair'][::-1])
        require(
            np.array_equal(direct, row['x']) and np.array_equal(reverse, -direct), 'pair reversal'
        )
        require(direct[0] != 0, 'zero geometric vote')
        reverse_judge = dict(row['verdict'], probabilities=row['verdict']['probabilities'][::-1])
        for op in (0, 2):
            y = first.answer(op, row['pair'], row['verdict'])
            inverse = first.answer(op + 1, row['pair'], row['verdict'])
            reverse_y = first.answer(op, row['pair'][::-1], reverse_judge)
            require(reverse_y == inverse == (-1 if y < 0 else 1 - y), 'teacher symmetry')
        ordered.append(direct)
        reversed_rows.append(reverse)
    return np.stack(ordered), np.stack(reversed_rows)


def fit(pre: bool, phi, bank: list, row: dict) -> tuple:
    driver = 'warm' if pre else 'shared'
    if pre:
        heads = [Head([(phi(raw), y) for raw, y in samples], True) for samples in bank]
        weights = lambda: np.stack([h.w for h in heads])
    else:
        # Same EWA direction loss as the primary experiment. Magnitudes affect only readout.
        heads = [Ranker(), Ranker()]
        weights = lambda: np.stack([h.weights() for h in heads])
    ends = {}
    billed = 0
    for j, g in enumerate(row['games'][driver][:12]):
        for q, x, y in paid(dict(games={driver: [g]}), driver):
            heads[q].train(phi(x) if pre else x, y)
            billed += 1
        if j in (8, 11):
            f = row['stream'][j * 8][0] // 2
            ends[f] = weights()[f]
    terminal = weights()
    require(np.array_equal(np.stack([ends[0], ends[1]]), terminal), 'changed after last course')
    require(row['fees'][driver] == billed, 'changed budget')
    return terminal, billed, max(getattr(h, 'drift', 0.0) for h in heads)


def audit(pre: bool) -> dict:
    module = second if pre else first
    src = json.loads(module.OUT.read_text())
    exam = Exam(src['panels'], json.loads(TEXTFILE.read_text())['keys'])
    pairing = Pairing(len(module.SEEDS), exam)
    raw, flip = check_panels(src['panels'])
    bank = [[], []]
    prior = 0
    if pre:
        rows = json.loads(first.OUT.read_text())['streams']
        for seed in sorted(rows):
            for family, features, target in paid(rows[seed], 'shared'):
                prior += 1
                if target:
                    bank[family].append((features, target))
        require(prior == src['prior_paid'], 'source budget')
    result = dict(source=digest(module.OUT), prior=prior)
    score = {}
    for kind, phi in [('sign', signs), ('continuous', np.tanh)]:
        direct = np.stack([phi(x) for x in raw])
        reverse = np.stack([phi(x) for x in flip])
        require(np.array_equal(reverse, -direct), 'representation reversal')
        limits = [envelope(direct, truth) for truth in exam.truth[::2]]
        mean = {
            k: {
                m: float(np.mean([row[k][m] for row in limits]))
                for m in ('strict_rate', 'half_rate')
            }
            for k in limits[0]
        }
        answers = []
        drift = 0.0
        fees = 0
        smallest = np.inf
        for seed in module.SEEDS:
            w, n, delta = fit(pre, phi, bank, src['streams'][str(seed)])
            drift = max(drift, delta)
            fees += n
            # Evaluate all four operations at one terminal set of weights.
            correct = []
            for op in range(4):
                z = (1 - 2 * (op % 2)) * (direct @ w[op // 2])
                rz = (1 - 2 * (op % 2)) * (reverse @ w[op // 2])
                require(np.array_equal(z, -rz) and (z != 0).all(), 'non-complementary tie')
                smallest = min(smallest, float(np.abs(z).min()))
                y = exam.truth[op]
                correct.append(np.where(y < 0, 0.5, (z > 0) == y))
            require(np.array_equal(correct[::2], correct[1::2]), 'opposite instruction')
            answers.append(correct[::2])
        a = np.array(answers)
        score[kind] = a
        base = np.where(exam.truth[::2] < 0, 0.5, (raw[:, 0] > 0) == exam.truth[::2])
        result[kind] = dict(
            limits=limits,
            mean=mean,
            receipts=fees,
            drift=drift,
            min_abs_margin=smallest,
            strict=pairing.measure(a),
            half=pairing.measure(a, True),
            family=exam.strict_components(a).mean(0).tolist(),
            versus_base=pairing.measure(a - base),
        )
        require(
            all(
                (exam.strict_components(a)[:, q] <= lim['antisymmetric']['strict_rate']).all()
                for q, lim in enumerate(limits)
            ),
            'exceeds bound',
        )
    result['continuous_minus_sign'] = pairing.measure(score['continuous'] - score['sign'])
    old = json.loads(
        (DATA / ('dune_engine_pretrain.json' if pre else 'dune_engine.json')).read_text()
    )
    require(
        result['sign']['strict'] == old['estimates']['warm' if pre else 'shared']['late'],
        'terminal and late snapshots',
    )
    if pre:
        pilot = json.loads((DATA / 'dune_engine_continuous.json').read_text())
        require(
            result['continuous']['strict'] == pilot['continuous']['strict'], 'continuous replay'
        )
    return result


def main() -> None:
    result = dict(primary=audit(False), pretrained=audit(True))
    target = DATA / 'dune_engine_ceiling.json'
    content = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if target.exists():
        require(content == target.read_text(), 'audit drift')
    else:
        target.write_text(content)
    print(content)


if __name__ == '__main__':
    main()
