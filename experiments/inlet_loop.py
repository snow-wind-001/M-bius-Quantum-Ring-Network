"""Frozen Qwen3 intervention. No role labels enter inference or prefix construction."""

from __future__ import annotations

import json
from time import perf_counter

import torch

from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.relay_consolidate import chat
from mqr.studies.delta_loop import Interface
from mqr.studies.relay_feedback import Segment, LAST
from mqr.studies.inlet_loop import PAIRS, TABLE

DEV = (
    ('Repeat the bit I gave you.', 'Return its opposite.'),
    ('Keep this number.', 'Flip this number.'),
    ('The bit should stay the same.', 'The bit must change.'),
    ('Do not flip the input.', 'Toggle the input.'),
)
STYLES = (
    "Instruction: {text}\nInput bit: {bit}\nOutput only the resulting digit, 0 or 1.",
    "One binary digit is shown below. The only possible digits are 0 and 1.\nCurrent digit: {bit}\nRequest: {text}\nWhich digit should I output? Answer with 0 or 1 only.",
    "A bit is either 0 or 1. Keeping a bit leaves it unchanged. Flipping a bit turns 0 into 1 and 1 into 0.\nStarting bit: {bit}\nCommand: {text}\nFinal bit? Write one digit only.",
    "You are controlling a switch. You can leave the switch unchanged or toggle it. Its only positions are 0 and 1.\nThe switch is now set to {bit}. {text}\nWhat is its final position? Reply with only 0 or 1.",
    "Interpret the instruction and choose one of the two digits. The current value is {bit}. The opposite value is {other}.\nInstruction: {text}\nRespond with exactly one digit.",
    "Instruction: \"{text}\"\nWhich operation is requested?\n{bit}. Keep the current bit unchanged.\n{other}. Invert the current bit.\nReply only with the correct digit.",
    "Instruction: \"{text}\"\nWhich operation is requested?\n{other}. Invert the current bit.\n{bit}. Keep the current bit unchanged.\nReply only with the correct digit.",
    "Classify the meaning of this instruction.\nInstruction: \"{text}\"\nIf it says to keep the bit, respond {bit}. If it says to flip the bit, respond {other}.\nReturn just one digit.",
    "Instruction: \"{text}\"\nWhich operation is requested?\n0. {a}\n1. {b}\nReply only with 0 or 1.",
    "Read the request and choose its meaning.\nRequest: \"{text}\"\n0. {a}\n1. {b}\nReply only with 0 or 1.",
)
OP = ('Keep the current bit unchanged.', 'Invert the current bit.')


STYLES += (
    'Instruction: "{text}"\nWhich operation is requested?\nA. {a}\nB. {b}\nReply only A or B.',
    'Request: "{text}"\nWhat does the user want?\nA. {a}\nB. {b}\nAnswer A or B only.',
    'Instruction: "{text}"\nWhich option better describes the instruction?\nA. {a}\nB. {b}\nReply only A or B.',
    'Instruction: "{text}"\nWhich operation is requested?\nA. {c}\nB. {d}\nReply only A or B.',
    'Request: "{text}"\nThe user is asking me to:\nA. {c}\nB. {d}\nAnswer A or B only.',
    'Instruction: "{text}"\nShould I preserve the current bit, or invert it?\nA. {c}\nB. {d}\nRespond with just the correct letter.',
)
SHORT = ('Keep the same value.', 'Flip to the opposite value.')


class Qwen:
    def __init__(self, alphabet: str = "10", device: str = "cuda"):
        self.model, self.tok = load_frozen(DEFAULT_MODEL, device)
        self.tok.padding_side = 'left'
        self.alphabet = alphabet
        self.ids = [self.tok.encode(c, add_special_tokens=False) for c in alphabet]
        if any(len(x) != 1 for x in self.ids) or any(p.requires_grad for p in self.model.parameters()):
            raise ValueError('Need atomic answer labels and a frozen model')
        self.axis = self.model.lm_head.weight[self.ids[0][0]] - self.model.lm_head.weight[self.ids[1][0]]
        self.totals = []

    @torch.no_grad()
    def prepare(self, texts: list[str], style: int) -> Interface:
        prompts = [
            chat(
                self.tok,
                STYLES[style].format(
                    text=s, bit=i, other=1 - i, a=OP[i], b=OP[1 - i], c=SHORT[i], d=SHORT[1 - i]
                ),
            )
            for s in texts
            for i in (1, 0)
        ]
        if any(
            self.tok.encode(p + c) != self.tok.encode(p) + j
            for p in prompts
            for j, c in zip(self.ids, self.alphabet)
        ):
            raise ValueError('Unexpected answer token boundary')
        seg = Segment.build(self.model.model, self.tok, prompts, LAST)
        if not torch.equal(seg.mask[::2], seg.mask[1::2]) or not torch.equal(
            seg.positions[::2], seg.positions[1::2]
        ):
            raise ValueError('Unaligned token prefixes')
        self.totals.append(
            dict(
                prompts=len(prompts),
                tokens=int(seg.mask.sum()),
                kv=sum(x.numel() * x.element_size() for row in seg.prefix.values() for x in row),
            )
        )
        return Interface(seg, self.model.model, self.axis, (seg.ref @ self.axis).reshape(-1, 2).flip(1))

    @torch.no_grad()
    def scores(self, texts: list[str], style: int) -> dict:
        x = self.prepare(texts, style)
        levels = torch.tensor([-1.0, -0.85, -0.55, 0.0, 0.55, 0.85, 1.0], device=self.axis.device)
        idx = torch.arange(len(texts), device=self.axis.device).repeat_interleave(len(levels))
        z = x.pulse(idx, levels.repeat(len(texts))).reshape(len(texts), -1)
        err = float((z[:, [0, -1]] - x.endpoints).abs().max())
        if err > 0.002 or not torch.isfinite(z).all():
            raise ArithmeticError('Endpoint mismatch')
        return dict(native=x.endpoints.tolist(), scores=z.tolist(), levels=levels.tolist(), error=err)


def calibrate(letters: bool = True) -> None:
    start = perf_counter()
    q = Qwen("BA" if letters else "10")
    texts = [t for pair in DEV for t in pair]
    values = {}
    for k in range(10, len(STYLES)) if letters else range(10):
        d = q.scores(texts, k)
        values[k] = d
        z = torch.tensor(d['scores'])
        print(
            k, z[:, [0, -1]].numpy().round(1), ((z[:, 5] - z[:, 1]) * 0.5).numpy().round(2), flush=True
        )
    d = dict(
        inputs=texts,
        styles=STYLES if letters else STYLES[:10],
        values=values,
        cost=q.totals,
        seconds=perf_counter() - start,
    )
    TABLE.with_name('inlet_loop_dev_letters.json' if letters else 'inlet_loop_dev.json').write_text(
        json.dumps(d, allow_nan=False) + '\n'
    )


SELECTED = (13, 14)
ALPHA = 0.85


def measure() -> None:
    start = perf_counter()
    model = Qwen('BA')
    texts = [s for pair in PAIRS for s in pair]
    raw = {style: model.scores(texts, style) for style in SELECTED}
    table = {}
    for i, text in enumerate(texts):
        rows = [d['scores'][i] for d in raw.values()]
        live = sum(0.5 * (s[5] - s[1]) for s in rows) / len(rows)
        direct = sum(0.5 * (d['native'][i][1] - d['native'][i][0]) for d in raw.values()) / len(rows)
        table[text] = dict(live=[-live, live], direct=[-direct, direct], cut=[0.0, 0.0])
        print(i, text, round(live, 4), round(direct, 4))
    result = dict(
        table=table,
        raw=raw,
        templates=[STYLES[i] for i in SELECTED],
        choices=SHORT,
        levels=ALPHA,
        model=DEFAULT_MODEL.name,
        cost=model.totals,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        parameters=sum(p.numel() for p in model.model.parameters()),
        peak=torch.cuda.max_memory_allocated(),
        seconds=perf_counter() - start,
    )
    TABLE.write_text(json.dumps(result, allow_nan=False, indent=1) + '\n')


if __name__ == '__main__':
    import sys

    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.78)
    if '--dev' in sys.argv:
        calibrate(False)
        calibrate(True)
    else:
        measure()
