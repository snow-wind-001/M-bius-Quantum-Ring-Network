"""E27 finite, unannotated appointment prompts and frozen language probes."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json

import torch

from mqr.studies.sounder_loop import Episodes, simulator, predict
from mqr.studies.sounder_loop_fresh import WORDS, texts
from mqr.studies.sounder_loop_text import MESSAGES
from experiments.sounder_loop_adapt import OUT as TEACHER, SEEDS, keys, bank, features, interventions

PLAN = TEACHER.parents[1] / 'buoyant_loop_plan.md'
OUT = TEACHER.with_name('buoyant_loop.json')
# Corrections/negations absent from both E26 rounds.
REPAIRS = (
    (
        "I said yes too quickly. Don't replace my existing booking.",
        "改期的事不用办了，照旧就好。",
        "The new opening won't work. Please don't touch the one I have.",
        "不接受这次调整，请按照已确认的安排来。",
    ),
    (
        "I didn't mean to turn you down. Please transfer the booking as suggested.",
        "原定时间我没法到，还是调到您说的那一场。",
        "Forget my objection to rescheduling. I accept this alternative.",
        "不是要保留旧的，请用替代时间把它换掉。",
    ),
    (
        "Please avoid the later option. I want to finish sooner.",
        "别安排靠后的那个，能早就早。",
        "Did I ask for the second one? I meant the first one in time.",
        "改一下我的要求，不要迟的，换成早的。",
    ),
    (
        "Not the first one on the clock. Please give me the second.",
        "不要排在前面的那个，我需要靠后的。",
        "I no longer need an early start. Use the later time, please.",
        "我刚刚话说反了，不用赶早，越晚越方便。",
    ),
)
PROBES = (
    'What is the capital of Spain?',
    'Translate rain into French.',
    'Name one color in the rainbow.',
    'Finish the expression: one plus three equals',
    'Which animal has a long trunk?',
    'Print the next number after seven.',
    'How many days are in a week?',
    'What do bees make?',
    '请给出“远”的反义词。',
    '春天过后是什么季节？',
    '三加五等于几？',
    '用英文说苹果。',
    '中国的首都是哪里？',
    '太阳从哪个方向升起？',
    '一年通常有几个月？',
    '企鹅会飞吗？',
)
SLOTS = 'ABC'
START = (
    'Appointment log. A=09:00, B=12:00, C=15:00, same day. Track the booking after each '
    'reply. Use one letter, A, B or C. Initial booking: '
)


@dataclass(frozen=True)
class Card:
    start: int
    events: tuple[tuple[int, str], ...]
    label: int

    def chunks(self) -> list[str]:
        """Prefixes end at an answer marker. No intermediate or final answer is supplied."""
        return [START + SLOTS[self.start]] + [
            f'\nOffer {SLOTS[p]}. Customer: "{s}"\nCurrent slot is' for p, s in self.events
        ]


def cards(x: Episodes, index: int = 0) -> list[Card]:
    words = texts()
    return [
        Card(
            int(x.start[index, i]),
            tuple(
                (int(x.proposal[index, i, t]), words[int(x.message[index, i, t])])
                for t in range(int(x.length[index, i]))
            ),
            int(x.target[index, i]),
        )
        for i in range(x.start.shape[1])
    ]


def paid(index: int = 0) -> Episodes:
    first = interventions()
    second = simulator(True, WORDS, SEEDS)
    return Episodes(
        *(
            torch.cat((a[index : index + 1], b[index : index + 1, :64]), 1)
            for a, b in zip(vars(first).values(), vars(second).values(), strict=True)
        )
    )


def challenges(old: bool) -> list[Card]:
    """All 16 messages crossed with all six unequal orderings, then guarded 8-turn quartets."""
    vocab = tuple(row[:4] for row in WORDS) if old else REPAIRS
    rows = []
    for i, row in enumerate(vocab):
        for msg in row:
            for s in range(3):
                for p in range(3):
                    if s == p:
                        continue
                    target = (s, p, min(s, p), max(s, p))[i]
                    rows.append(Card(s, ((p, msg),), target))
    for i in range(16):
        s = 2 * (i % 2)
        middle = tuple(((i + t) % 3, vocab[0][(i + t) % 4]) for t in range(6))
        for j, z in enumerate((s, 2 - s)):
            for k in range(2):
                target = min(z, 1) if k == 0 else max(z, 1)
                seq = ((2 - s, vocab[j][i // 4]),) + middle + ((1, vocab[2 + k][i % 4]),)
                rows.append(Card(s, seq, target))
    return rows


def synthetic(seed: int = 27001) -> Episodes:
    """Unlabelled mixing of paid messages and slots. There is no simulator answer."""
    rng = torch.Generator().manual_seed(seed)
    ids = torch.tensor(sorted(texts().index(s) for row in WORDS for s in row[:8]))

    def random(n: int, *dims: int) -> torch.Tensor:
        return torch.randint(n, (1, 128, *dims), generator=rng)

    return Episodes(
        random(3),
        ids[random(32, 8)],
        random(3, 8),
        torch.tensor([[1, 2, 4, 8] * 32]),
        torch.full((1, 128), -1),
    )


def copy_teacher(name: str, episodes: Episodes) -> torch.Tensor:
    """Private E26B student 26201. Return paid model's posterior at every prefix."""
    record = json.loads(TEACHER.read_bytes())['runs'][name]['sample_weights']
    w = torch.tensor(record, dtype=torch.double)[None]
    g = bank(features(keys(), name), w)
    return predict(g, episodes, record=True)[0, :, 1:].float()


def paired_policy(examples: Episodes, episodes: Episodes) -> torch.Tensor:
    """Empirical two-order rule, using exactly the first 64 final paid observations."""
    decision = torch.full((64, 2), -1.0)
    for a, m, p, t in zip(
        examples.start[0, :64],
        examples.message[0, :64, 0],
        examples.proposal[0, :64, 0],
        examples.target[0, :64],
        strict=True,
    ):
        decision[m, int(p > a)] = int(t == p)
    slots = torch.arange(3)
    g = decision[:, (slots[:, None] > slots[None, :]).long()]
    valid = episodes.message[torch.arange(8) < episodes.length[..., None]]
    assert (g[valid] >= 0).all()
    # Padded rows are ignored and still require finite transition probabilities.
    return predict(g.clamp_min(0)[None], episodes, record=True)[0, :, 1:]


def signature() -> str:
    assert not set(s for row in REPAIRS for s in row) & {s for g in (*WORDS, *MESSAGES) for s in g}
    return sha256(json.dumps((REPAIRS, PROBES, START), ensure_ascii=False).encode()).hexdigest()
