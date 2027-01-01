"""Low-feedback CLeAR adaptation. See analysis/readout_clear_plan.md for scope."""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'analysis/readout_clear_plan.md'
RESULTS = ROOT / 'analysis/results'
TASKS = ('CN', 'MA', 'PC', 'EP')
CLASSES = (5, 5, 2, 2)
MODELS = ('shared', 'separate', 'narrow', 'decay', 'gru', 'gru_replay')
BANDS = ((1, 40), (41, 60), (61, 80), (81, 100))
PAIRS = np.array(list(itertools.combinations(range(1, 8), 2))).T
N = 16
EXAM = 8


@dataclass
class Words:
    """Mapped input, stripe [B,T], lengths and labels [B]. Padding is ignored."""

    u: np.ndarray
    stripe: np.ndarray
    length: np.ndarray
    y: np.ndarray

    def take(self, index: slice | np.ndarray) -> Words:
        return Words(*(a[index] for a in vars(self).values()))

    def observed(self) -> tuple[np.ndarray, ...]:
        return self.u, self.stripe, self.length

    def identities(self) -> Iterator[tuple[bytes, bytes]]:
        for u, stripe, length in zip(*self.observed()):
            yield u[:length].tobytes(), stripe[:length].tobytes()


def arithmetic(raw: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Evaluate alternating digits and operators 5,6,7 (+,-,*) modulo five."""
    term = raw[:, 0].astype(np.int64)
    total = np.zeros_like(term)
    for i in range(2, raw.shape[1], 2):
        op, digit = raw[:, i - 1], raw[:, i].astype(np.int64)
        live = lengths > i
        total += np.where(live & (op != 7), term, 0)
        updated = np.where(op == 7, term * digit, np.where(op == 6, -digit, digit))
        term = np.where(live, updated % 5, term)
    return (term + total) % 5


def generate(task: int, lengths: np.ndarray, rng: np.random.Generator) -> Words:
    """Independent distributional implementation of the four FA mappings."""
    size = len(lengths)
    width = int(lengths.max())
    if lengths.min() < 1 or task not in range(4):
        raise ValueError('Expected positive lengths and a valid task')
    valid = np.arange(width) < lengths[:, None]
    stripe = np.zeros(valid.shape, np.uint8)
    position = rng.integers(1, np.maximum(2, lengths))
    live = np.flatnonzero(lengths > 1)
    stripe[live, position[live]] = 1
    if task in (2, 3):
        u = rng.integers(0, 8, valid.shape)
        bit = u >= 4
        parity = np.sum(bit & valid, axis=1) % 2
        transition = np.sum((bit[:, 1:] != bit[:, :-1]) & valid[:, 1:], axis=1) % 2
        y = parity if task == 2 else transition
    else:
        # Contiguous code groups, independently randomized within each group.
        offsets = np.array([0, 2, 4, 6, 7, 0, 3, 6])
        sizes = np.array([2, 2, 2, 1, 1, 3, 3, 2])
        raw = rng.integers(5, 8, valid.shape)
        if task == 0:
            y = ((raw - 6) * valid).sum(axis=1) % 5
        else:
            raw[:, ::2] = rng.integers(0, 5, (size, (width + 1) // 2))
            y = arithmetic(raw, lengths)
        u = offsets[raw] + rng.integers(sizes[raw])
    return Words((u * valid).astype(np.uint8), stripe, lengths, y.astype(np.int64))


def stream(seed: int, task: int, size: int) -> Words:
    """Use separate per-task learning streams, invariant to curriculum order."""
    rng = np.random.default_rng([seed, task, 0])
    batch = generate(task, rng.integers(1, 41, size), rng)
    padding = ((0, 0), (0, 40 - batch.u.shape[1]))
    batch.u = np.pad(batch.u, padding)
    batch.stripe = np.pad(batch.stripe, padding)
    return batch


def exam(seed: int, band: int) -> list[Words]:
    """Generate an independent panel. PC and EP use identical mapped inputs."""
    lo, hi = BANDS[band]
    sizes = np.repeat(np.arange(lo, hi + 1), EXAM)
    return [generate(t, sizes, np.random.default_rng([seed, min(t, 2), 1, band]))
            for t in range(4)]


def digest(words: list[Words]) -> str:
    """Record all panel inputs, lengths, stripes and answers for replay checks."""
    h = hashlib.sha256()
    for batch in words:
        for a in vars(batch).values():
            h.update(a.tobytes())
    return h.hexdigest()


def features(u: np.ndarray, stripe: np.ndarray, length: np.ndarray,
             mode: str = 'separate') -> np.ndarray:
    """Exact closed form for the orthogonal sign and rotation bank, [B,14 or 56]."""
    del stripe
    live = np.arange(u.shape[1]) < length[:, None]
    # Number of occurrences at or above each threshold, ignoring padding.
    hist = np.array([((u >= k) & live).sum(axis=1) for k in range(1, 8)]).T
    last = u[np.arange(len(u)), length - 1]
    k = np.arange(1, 8)
    endpoints = (u[:, :1] >= k) ^ (last[:, None] >= k)
    parts = [1 - 2 * (hist % 2), 1 - 2 * endpoints]
    if mode != 'narrow':
        a, b = PAIRS - 1
        steps = hist[:, a] + hist[:, b] - length[:, None]
        angle = (2 * np.pi / 5) * (steps % 5)
        parts.extend((np.cos(angle), np.sin(angle)))
    x = np.column_stack(parts).astype(np.float64)
    if mode == 'decay':
        x *= 0.9 ** (length[:, None] - 1)
    return x


class Ridge:
    """Incremental centered least squares. Cached Gram matrices are optimizer state."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.shared = mode == 'shared'
        self.width = (14 if mode == 'narrow' else 56) + (4 if self.shared else 1)
        heads = (5,) if self.shared else CLASSES
        self.w = [np.zeros((self.width, c)) for c in heads]
        self.g = [8. * np.eye(self.width) for _ in heads]
        self.b = [np.zeros_like(w) for w in self.w]

    def design(self, task: int, observations: tuple[np.ndarray, ...]) -> np.ndarray:
        x = features(*observations, mode=self.mode)
        bias = np.zeros((len(x), 4 if self.shared else 1))
        bias[:, task if self.shared else 0] = 1
        return np.column_stack((x, bias))

    def predict(self, task: int, x: np.ndarray) -> np.ndarray:
        return (x @ self.w[0 if self.shared else task][:, :CLASSES[task]]).argmax(1)

    def learn(self, task: int, x: np.ndarray, y: np.ndarray) -> float:
        i = 0 if self.shared else task
        targets = np.zeros((len(y), self.w[i].shape[1]))
        targets[:, :CLASSES[task]] = np.eye(CLASSES[task])[y] - 1 / CLASSES[task]
        self.g[i] += x.T @ x
        self.b[i] += x.T @ targets
        now = np.linalg.solve(self.g[i], self.b[i])
        delta = float(np.linalg.norm(now - self.w[i]))
        self.w[i] = now
        return delta

    def costs(self) -> dict:
        return dict(trainable=sum(w.size for w in self.w),
                    active_prediction=[self.width * c for c in CLASSES],
                    state_bytes=(14 if self.mode == 'narrow' else 56) * 8,
                    parameter_bytes=sum(w.nbytes for w in self.w),
                    optimizer_bytes=sum(m.nbytes for m in self.g + self.b))


def gru_inputs(obs: tuple[np.ndarray, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover four input channels in upstream order. Read state at last live step."""
    u, stripe, length = obs
    channels = np.stack([stripe, u % 2, (u >> 1) % 2, u >> 2], 2)
    return torch.from_numpy(channels).float(), torch.from_numpy(length)


class Student(nn.Module):
    """Trainable shared recurrent baseline with task-specific output layers."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.cell = nn.GRU(4, 16, batch_first=True)
        self.heads = nn.ModuleList(nn.Linear(16, c) for c in CLASSES)

    def forward(self, task: int, x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.cell(x)
        return self.heads[task](hidden[torch.arange(len(x)), n - 1])

    def weights(self) -> torch.Tensor:
        return torch.cat([p.detach().flatten() for p in self.parameters()])

    def costs(self, optimizer: torch.optim.Optimizer) -> dict:
        cell = sum(p.numel() for p in self.cell.parameters())
        return dict(trainable=self.weights().numel(),
                    active_prediction=[cell + 17 * c for c in CLASSES],
                    state_bytes=16 * 4,
                    parameter_bytes=self.weights().numel() * 4,
                    optimizer_bytes=sum(v.numel() * v.element_size()
                                        for d in optimizer.state.values() for v in d.values()))


def teach(seed: int, mode: str, batches: list[Words], schedule: list[int],
          keep: set[int]) -> tuple[dict, dict]:
    """Lock each prediction before feedback. No exam input is accepted here."""
    neural = mode.startswith('gru')
    if neural:
        model = Student(seed)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    else:
        model = Ridge(mode)
    rng = np.random.default_rng([seed, 7])
    seen = [0] * 4
    memory = {}
    logs = dict(predictions=[], correct=[], step_l2=[], infer_ms=[], learn_ms=[],
                replay_count=[], replay_bytes=0)
    snapshots = {}
    for tick, task in enumerate(schedule + [-1]):
        if tick in keep:
            snapshots[tick] = copy.deepcopy(model.state_dict() if neural else model.w)
        if task < 0:
            break
        word = batches[task].take(slice(seen[task], seen[task] + N))
        start = time.perf_counter()
        if neural:
            x = gru_inputs(word.observed())
            logits = model(task, *x)
            pred = logits.detach().argmax(1).numpy()
        else:
            x = model.design(task, word.observed())
            pred = model.predict(task, x)
        logs['predictions'].append(''.join(map(str, pred)))
        logs['infer_ms'].append((time.perf_counter() - start) * 1e3)
        start = time.perf_counter()
        y = word.y
        if not neural:
            step = model.learn(task, x, y)
            replay = 0
        else:
            before = model.weights()
            loss = nn.functional.cross_entropy(logits, torch.from_numpy(y), reduction='sum')
            old = [k for k in memory if k != task]
            replay = 4 if old else 0
            if replay:
                chosen = rng.choice(len(old) * N, replay, replace=False)
                for i, k in enumerate(old):
                    items = chosen[chosen // N == i] % N
                    if len(items):
                        past = memory[k].take(items)
                        out = model(k, *gru_inputs(past.observed()))
                        loss += nn.functional.cross_entropy(
                            out, torch.from_numpy(past.y), reduction='sum')
            optimizer.zero_grad(set_to_none=True)
            (loss / (N + replay)).backward()
            optimizer.step()
            step = float(torch.linalg.vector_norm(model.weights() - before))
            if mode == 'gru_replay' and seen[task] == 0:
                # Do not keep a view referencing unpaid future labels.
                memory[task] = word.take(np.arange(N))
        seen[task] += N
        logs['learn_ms'].append((time.perf_counter() - start) * 1e3)
        logs['step_l2'].append(step)
        logs['correct'].append(int((pred == y).sum()))
        logs['replay_count'].append(replay)
    logs['replay_bytes'] = sum(v.nbytes for b in memory.values() for v in vars(b).values())
    logs.update(model.costs(optimizer) if neural else model.costs())
    return snapshots, logs


@torch.inference_mode()
def grade(mode: str, snapshots: dict, panel: list[Words], tasks: tuple[int, ...]) -> dict:
    """Apply frozen snapshots, returning counts per task. Grade only after teaching."""
    neural = mode.startswith('gru')
    if neural:
        model = Student(0).eval()
        data = [gru_inputs(panel[t].observed()) for t in tasks]
    else:
        model = Ridge(mode)
        data = [model.design(t, panel[t].observed()) for t in tasks]
    result = {}
    for tick, weights in snapshots.items():
        if neural:
            model.load_state_dict(weights)
        else:
            model.w = weights
        counts = []
        for t, x in zip(tasks, data):
            if neural:
                pred = model(t, *x).argmax(1).numpy()
            else:
                pred = model.predict(t, x)
            counts.append(int((pred == panel[t].y).sum()))
        result[tick] = counts
    return result


def panel_info(panel: list[Words], batches: list[Words]) -> dict:
    """Report overlap and the exact nested-score bound on these binary pairs."""
    pc, ep = panel[2].y, panel[3].y
    conflict = [int(((pc == value) & (ep != value)).sum()) for value in (0, 1)]
    overlaps = []
    for test, train in zip(panel, batches):
        ids = set(train.take(slice(0, 64)).identities())
        overlaps.append(sum(i in ids for i in test.identities()))
    return dict(sha256=digest(panel), n=len(pc), overlap=overlaps, conflicts=conflict,
                binary_bound=1 - min(conflict) / (2 * len(pc)))


def development(seed: int) -> dict:
    """ID-only single-task diagnostic and future-aware joint interleaving."""
    batches = [stream(seed, t, 4096) for t in range(4)]
    panel = exam(seed, 0)
    out = dict(seed=seed, train_sha256=digest(batches), id_sha256=digest(panel))
    for mode in ('separate', 'gru'):
        single = []
        for task in range(4):
            snaps, _ = teach(seed, mode, batches, [task] * 256, {4, 16, 64, 256})
            single.append(grade(mode, snaps, panel, (task,)))
        joint, _ = teach(seed, mode, batches, list(range(4)) * 4, {16})
        out[mode] = dict(single=single, joint=grade(mode, joint, panel, tuple(range(4))))
        if mode == 'separate':
            assert out[mode]['joint'][16] == [s[4][0] for s in single]
    return out


def evaluate(seed: int) -> dict:
    """Cross each seed with two schedules, then unseal independent exams."""
    batches = [stream(seed, t, 128) for t in range(4)]
    runs, saved = {}, {}
    for name, order in [('forward', [0, 1, 2, 3]), ('reverse', [3, 2, 1, 0])]:
        ordered = order + order[:1]
        schedule = [task for task in ordered for _ in range(4)]
        runs[name] = {}
        for mode in MODELS:
            snaps, log = teach(seed, mode, batches, schedule, set(range(21)))
            runs[name][mode] = log
            saved[name, mode] = snaps
    panels = [exam(seed, i) for i in range(4)]
    for (name, mode), snaps in saved.items():
        log = runs[name][mode]
        log['id_correct'] = grade(mode, snaps, panels[0], tuple(range(4)))
        log['ood_correct'] = [grade(mode, {16: snaps[16]}, p, tuple(range(4)))[16]
                              for p in panels[1:]]
    return dict(seed=seed, train_sha256=digest(batches), runs=runs,
                panels=[panel_info(p, batches) for p in panels])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['dev', 'eval'])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or RESULTS / f'readout_clear_{args.stage}.json'
    torch.set_num_threads(1)
    seeds = range(4400, 4404) if args.stage == 'dev' else range(4500, 4532)
    run = development if args.stage == 'dev' else evaluate
    record = dict(stage=args.stage, plan=hashlib.sha256(PLAN.read_bytes()).hexdigest(),
                  source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  torch=torch.__version__, numpy=np.__version__, python=platform.python_version(),
                  threads=torch.get_num_threads(), blas=os.environ.get('OPENBLAS_NUM_THREADS'),
                  tasks=TASKS, bands=BANDS, samples_per_length=EXAM, streams=[])
    start = time.perf_counter()
    for seed in seeds:
        record['streams'].append(run(seed))
        print(args.stage, seed, round(time.perf_counter() - start, 2), flush=True)
    record['elapsed_seconds'] = time.perf_counter() - start
    output.write_text(json.dumps(record, separators=(',', ':'), allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
