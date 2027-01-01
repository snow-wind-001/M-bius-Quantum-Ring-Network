"""Independently reconstruct E32 histories, exam tables, all commitments and spending."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.loom_growth import RESULT, hashes
from experiments.loom_growth_games import PANEL, SEEDS, checked, load

DEST = RESULT.with_name('loom_growth_check.json')


def evidence(batch: tuple) -> dict:
    """Independent closed-form response arrays [1024 or 1536,72] from board geometry."""
    stones, t, p, lengths, y, eps = batch
    points = stones[:, :72].astype(int)
    x = np.where(points // 10 + 4*(points % 10) > 22, 1., -1.).reshape(-1, 3, 24)
    assert not x.reshape(-1, 3, 12, 2).sum(axis=2).any()
    idx = (np.arange(24)+t[:, None, None]) % 24
    def shifted(z):
        return np.take_along_axis(z > 0, idx, axis=2).reshape(len(t), 72)
    # Under the two balance constraints and diagonal noise, each observed color has
    # ten centered modes plus a mean mode. Obtain the same linear map by regression.
    phase = np.arange(1, 12)[:, None] * np.arange(23, -1, -1)*np.pi/12
    f = np.empty((22, 24))
    f[::2] = np.cos(phase)/np.sqrt(12.)
    f[1::2] = np.sin(phase)/np.sqrt(12.)
    cov = (12/11)*(f.T @ f)
    fifo = (x[:, :, 2:] + .5*eps) @ np.linalg.solve(cov[2:, 2:]+.25*np.eye(22), cov[2:])
    spin = x + .5*eps @ f
    exact = shifted(x)
    if len(lengths):
        target = np.repeat(p, lengths)
        valid = target >= 0
        expected = exact[np.arange(len(y)), target]
        assert np.array_equal(expected[valid], y[valid])
        assert len(target) == 1024 and lengths.min() >= 48 and lengths.max() <= 80
    else:
        assert np.array_equal(exact, y)
    return {'spin': shifted(spin), 'queue': exact, 'shift': shifted(fifo)}


def unpack(hexes: str) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes.fromhex(hexes), dtype='u1')).astype(bool)


def prior(name: str, previous: list, size: int) -> np.ndarray:
    flat = np.full(size, 1/size)
    if not previous or name == 'scratch':
        return flat
    if name == 'latest':
        weights = np.zeros(size)
        weights[previous[-1] % 24::24] = .75/(size//24)
        return .25*flat + weights
    counts = np.bincount(previous, minlength=size) / len(previous)
    segments = size//24
    offset = np.tile(counts.reshape(segments, -1).sum(0), segments)
    return .25*flat + .25*counts + .5*offset/segments


def audit(name: str, log: dict, answers: np.ndarray, y: np.ndarray) -> int:
    """Replay from a stream of commitments. Unknown boundaries cannot reset the learner."""
    action, bought = unpack(log['actions']), unpack(log['probe'])
    assert len(y) == len(action) == len(bought)
    assert np.count_nonzero(action == y) == log['hits']
    paid = current = at = ties = 0
    registered, alarms, records = [], [], []
    size = 24 if name == 'single' else 72
    enabled = set(range(size//24))
    queue = name == 'queue'
    fixed = name in ('fixed', 'queue')
    owned = enabled.copy() if fixed else {0}
    created = run = temporary = held = 0
    while at < len(y) and paid < 512:
        start = at
        weights = prior(name, registered, size)
        assert abs(weights.sum()-1) < 1.e-12
        winner = -1
        if not queue:
            created += len(enabled-owned)
        for _ in range(24):
            assert not bought[at]
            if not queue:
                run += len(enabled)
                held += len(owned)
                temporary += len(enabled-owned)
            # Signed margin is scale-invariant. Ties are independently checked by
            # repeating the exact FP64 dot product used by the action interface.
            row = answers[at, :size]
            margin = weights[row].sum()-weights[~row].sum()
            if abs(margin) < 1.e-13*weights.sum():
                ties += 1
                margin = weights @ (2.*row-1.)
            assert bool(margin > 0) == action[at], (name, at, margin)
            correct = (action[at] == y[at])
            label = (action[at] == correct)
            weights[row == label] *= 1.9
            weights[row != label] *= .1
            paid += 1
            at += 1
            if np.max(weights) >= 50:
                winner = current = int(np.argmax(weights))
                registered.append(current)
                owned.add(current//24)
                break
            if at == len(y) or paid == 512:
                if at == len(y) and paid < 512 and at-start < 24:
                    winner = -2
                break
        records.append([start, at, winner])
        recent = []
        due = at+3
        while at < len(y) and paid < 512:
            assert bool(bought[at]) == (at == due)
            assert action[at] == answers[at, current]
            if not queue:
                run += 1
                held += len(owned)
            if at == due:
                recent = (recent + [action[at] != y[at]])[-4:]
                paid += 1
                if sum(recent) >= 2:
                    alarms.append(at)
                    at += 1
                    break
                due = at + (1 if any(recent) else 4)
            at += 1
    assert not bought[at:].any() and np.array_equal(action[at:], answers[at:, current])
    if not queue:
        run += len(y)-at
        held += (len(y)-at)*len(owned)
    assert log['alarms'] == alarms and log['rounds'] == records
    assert paid == log['paid'] <= 512
    assert log['resources'] == dict(created=created, histories=run, shadow=temporary,
                                   peak=0 if queue else len(enabled), held=held,
                                   final=0 if queue else len(owned))
    return ties


def main() -> None:
    base = load()
    data = json.loads(RESULT.read_bytes())
    assert data['sources'] == hashes()
    panel = checked(PANEL, base)
    for mode, z in evidence(panel).items():
        counts = (z[:, :, None] == panel[4][:, None, :]).sum(0)
        assert np.array_equal(counts, data['exams']['bits' if mode == 'queue' else mode])
    ties, games, payments = {}, 0, 0
    for seed in SEEDS:
        source = checked(seed, base)
        rec = data['records'][str(seed)]
        assert rec['programs'] == source[2].tolist() and rec['lengths'] == source[3].tolist()
        bank = evidence(source)
        for name, log in rec['paths'].items():
            tied = audit(name, log, bank.get(name, bank['spin']), source[4])
            ties[name] = ties.get(name, 0)+tied
            games += len(source[4])
            payments += log['paid']
    result = dict(games=games, payments=payments, numerical_tie_checks=ties,
                  hashes={p.name: sha256(p.read_bytes()).hexdigest()
                          for p in (RESULT, Path(__file__))})
    if DEST.exists():
        assert json.loads(DEST.read_bytes()) == result
    else:
        with DEST.open('x') as f:
            json.dump(result, f, indent=2)
    print(result)


if __name__ == '__main__':
    main()
