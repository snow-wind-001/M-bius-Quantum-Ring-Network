"""An exactly marginalized three-state scheduling cell with weak episode feedback."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np
import torch
from torch.nn import functional as F

from mqr.studies.sounder_loop_text import MESSAGES, OUT, PLAN, digest, texts

CLOCK = 3
MAX = 8
SEEDS = tuple(range(26051, 26083))
GROUPS = 128
NATURAL = 256
BLOCK = 8
LABELS = 128


def update_oracle(slot: int, proposed: int, op: int) -> int:
    """Used only for generating weak final labels."""
    return (slot, proposed, min(slot, proposed), max(slot, proposed))[op]


@dataclass
class Episodes:
    """Initial slot, message rows, proposals, durations and final labels [students, episodes, ...]."""

    start: torch.Tensor
    message: torch.Tensor
    proposal: torch.Tensor
    length: torch.Tensor
    target: torch.Tensor

    def subset(self, i: slice) -> Episodes:
        return Episodes(*(v[:, i] for v in vars(self).values()))


def simulator(
    training: bool, messages: tuple = MESSAGES, seeds: tuple = SEEDS, test_seed: int = 26199
) -> Episodes:
    """Produce fixed streams with only customer text, slot numbers and final answers."""
    index = {s: i for i, s in enumerate(sorted(s for row in messages for s in row))}
    ids = [[index[s] for s in row] for row in messages]
    streams = []
    for seed in seeds if training else (test_seed,):
        rng = np.random.default_rng(seed)
        rows = []

        def sample(op: int) -> int:
            return ids[op][int(rng.integers(8)) + (0 if training else 8)]

        def add(a: int, q: list[int], p: list[int], y: int) -> None:
            rows.append((a, q + [0] * (MAX - len(q)), p + [0] * (MAX - len(q)), len(q), y))

        for i in range(LABELS if training else NATURAL * 4):
            t = int(rng.choice((1, 2, 4, 8))) if training else 2 ** (i // NATURAL)
            a = int(rng.integers(3))
            state = a
            q, p = [], []
            for _ in range(t):
                op = int(rng.integers(4))
                b = int(rng.integers(3))
                state = update_oracle(state, b, op)
                q.append(sample(op))
                p.append(b)
            add(a, q, p, state)
        if not training:
            for length in (2, 4, 8):
                for _ in range(GROUPS):
                    a = 2 * int(rng.integers(2))
                    middle = [sample(0) for _ in range(length - 2)]
                    p = [2 - a] + rng.integers(3, size=length - 2).tolist() + [1]
                    first = [sample(0), sample(1)]
                    final = [sample(2), sample(3)]
                    for j, z in enumerate((a, 2 - a)):
                        for k in range(2):
                            add(a, [first[j]] + middle + [final[k]], p, update_oracle(z, 1, 2 + k))
        streams.append(rows)
    return Episodes(
        *(torch.tensor([[r[j] for r in seq] for seq in streams], dtype=torch.long) for j in range(5))
    )


@dataclass
class Evidence:
    """LM-only channels. The integer row selects text, never a label."""

    scores: torch.Tensor  # [64,3,7], reference | injected | direct
    hidden: torch.Tensor  # [64,3,7,64]
    role: torch.Tensor  # [64,4]
    key: torch.Tensor  # [64,64]

    @classmethod
    def from_records(cls, rows: dict, aux: dict) -> Evidence:
        def convert(v: list) -> torch.Tensor:
            return torch.tensor(v, dtype=torch.float64)

        order = sorted(rows)
        return cls(
            convert([[x['score'] for x in rows[s]] for s in order]),
            convert([[x['hidden'] for x in rows[s]] for s in order]),
            convert([aux[s]['scores'] for s in order]),
            convert([aux[s]['key'] for s in order]),
        )

    @classmethod
    def load(cls) -> Evidence:
        data = json.loads(OUT.read_bytes())
        if (
            data['corpus'] != digest()
            or data['plan'] != sha256(PLAN.read_bytes()).hexdigest()
            or sorted(data['rows']) != texts()
        ):
            raise ValueError('Qwen/source mismatch')
        return cls.from_records(data['rows'], data['aux'])

    def semantic(self) -> torch.Tensor:
        return F.normalize(self.role - self.role.mean(-1, keepdim=True), dim=-1)


def initial(students: int, kind: str = 'live') -> torch.Tensor:
    """Return trainable values independently for each student."""
    size = 10 if kind == 'ordered' else 196
    return torch.zeros(students, size, dtype=torch.float64)


def gates(data: Evidence, w: torch.Tensor, kind: str) -> torch.Tensor:
    """[students,text,proposal,previous] probabilities of taking this proposal."""
    order = torch.arange(3)
    sign = torch.sign(order[:, None] - order[None, :]).to(w)
    if kind == 'last':
        return torch.ones(len(w), len(data.scores), 3, 3, dtype=w.dtype)
    if kind == 'rules':
        role = data.role.softmax(-1)
        take = torch.stack(
            (torch.zeros_like(sign), torch.ones_like(sign), (sign < 0).double(), (sign > 0).double()), -1
        )
        return (role @ take.reshape(-1, 4).T).reshape(1, -1, 3, 3).expand(len(w), -1, -1, -1)
    if kind == 'ordered':
        x = F.pad(data.semantic(), (0, 1), value=0.5)
        score = 4 * (w.reshape(len(w), 2, 5) @ x.T)
        return (score[:, 0, :, None, None] + score[:, 1, :, None, None] * sign).sigmoid()
    if kind not in ('live', 'end', 'cut'):
        raise ValueError(kind)
    sl = slice(4, 7) if kind == 'end' else slice(1, 4)
    base = data.scores[:, :, 0]
    hidden = data.hidden
    common = F.normalize(hidden[:, :, 0], dim=-1)
    dc = data.scores[:, :, sl] - base[:, :, None]
    dh = F.normalize(hidden[:, :, sl] - hidden[:, :, :1], dim=-1)

    def contract(v: torch.Tensor, feature: torch.Tensor) -> torch.Tensor:
        return (v @ feature.reshape(-1, 64).T).reshape(len(w), *feature.shape[:-1])

    b = w[:, :4, None, None]
    read = (np.log(0.85 / 0.15) + b[:, 0] + 4 * contract(w[:, 4:68], common)).sigmoid()
    if kind == 'cut':
        read = read * 0
    old = b[:, 1] + (1 + b[:, 2]) * base + 4 * contract(w[:, 68:132], common)
    adjust = (1 + b[:, 3, :, None]) * dc + 4 * contract(w[:, 132:196], dh)
    return (old[..., None] + read[..., None] * adjust).sigmoid()


def step(q: torch.Tensor, g: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Probability-preserving selective overwrite [students,batch,3]."""
    moved = q * g
    return q - moved + moved.sum(-1, keepdim=True) * F.one_hot(b, 3)


def predict(
    bank: torch.Tensor, items: Episodes, ring: bool = True, reset: bool = False, record: bool = False
):
    """Exact finite-state marginalization. Does not consult episode targets."""
    batch = len(bank)
    q = F.one_hot(items.start, 3).to(bank).expand(batch, -1, -1)
    state = q
    trace = [state]
    i = torch.arange(batch)[:, None]
    for t in range(MAX):
        p = items.proposal[:, :, t]
        g = bank[i, items.message[:, :, t], p]
        old = state.roll(-t, -1) if ring else state
        prior = q if reset else old
        updated = step(prior, g, p)
        # Write the signed change in the current rotating frame, then advance.
        delta = torch.where((items.length > t)[..., None], updated - old, 0.0)
        state = (state + delta.roll(t, -1)).roll(1, -1) if ring else state + delta
        trace.append(state.roll(-t - 1, -1) if ring else state)
    return torch.stack(trace, dim=-2) if record else trace[-1]


def summary(probs: torch.Tensor, items: Episodes) -> dict[str, torch.Tensor]:
    """Student vectors, common held-out evaluation only."""
    hit = (probs.argmax(-1) == items.target).double()
    basic = hit[:, : 4 * NATURAL].reshape(len(hit), 4, NATURAL)
    groups = hit[:, 4 * NATURAL :].reshape(len(hit), 3, GROUPS, 2, 2)
    complete = groups.amin((-1, -2))
    metrics = dict(
        natural=basic.mean((1, 2)),
        quartet=complete.mean((1, 2)),
        individual=groups.mean((1, 2, 3, 4)),
        prefix_pair=groups.amin(-2).mean((1, 2, 3)),
        final_pair=groups.amin(-1).mean((1, 2, 3)),
    )
    metrics.update({f'n{2**i}': basic[:, i].mean(1) for i in range(4)})
    metrics.update({f'q{2**(i+1)}': complete[:, i].mean(1) for i in range(3)})
    return metrics


def retrieve(data: Evidence, before: Episodes, after: Episodes) -> torch.Tensor:
    """Three-neighbor episode voting by previous slot and two most recent user edits."""

    def rep(rows: Episodes) -> torch.Tensor:
        z = [F.one_hot(rows.start, 3).double()]
        for i in (1, 2):
            mask = (rows.length >= i)[..., None]
            index = (rows.length - i).clamp_min(0)[..., None]
            p = rows.proposal.gather(-1, index).squeeze(-1)
            m = rows.message.gather(-1, index).squeeze(-1)
            z.extend([mask * F.one_hot(p, 3), mask * data.semantic()[m], mask * data.key[m]])
        return F.normalize(torch.cat(z, -1), dim=-1)

    a, b = rep(before), rep(after)
    closest = (b @ a.mT).argsort(dim=-1, descending=True, stable=True)[..., :3]
    labels = before.target[torch.arange(len(a))[:, None, None], closest]
    return F.one_hot(labels, 3).double().mean(-2)
