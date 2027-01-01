"""The E23 public table needs only CPU access. Text is the key and bit 0 always precedes bit 1."""

from __future__ import annotations

import json
import math
from pathlib import Path

PAIRS = (
    ("Keep the bit as it is.", "Flip the bit to its opposite."),
    ("Leave the switch where it is.", "Move the switch to the other position."),
    ("Use the original bit unchanged.", "Use the opposite of the original bit."),
    ("I want the same digit back.", "I want the other digit back."),
    ("Copy the input exactly.", "Invert the input."),
    ("Don't change the value.", "Don't keep the current value. Change it."),
    ("Please preserve this setting.", "Please reverse this setting."),
    ("Stick with the original choice.", "Switch to the other choice."),
    ("Pass the bit through without modifying it.", "Toggle the bit before passing it on."),
    (
        "I thought about flipping it, but leave it alone.",
        "I thought about keeping it, but flip it instead.",
    ),
    ("The old value still stands.", "Replace the old value with its complement."),
    ("Ignore the request to invert it. Keep it.", "Ignore the request to keep it. Invert it."),
)
TABLE = Path(__file__).resolve().parents[2] / 'analysis/results/inlet_loop.json'


def load() -> dict[str, dict[str, list[float]]]:
    """Return signed real logit contrasts indexed by public text, interface and input bit."""
    data = json.loads(TABLE.read_text(encoding='utf-8'))['table']
    if set(data) != {x for p in PAIRS for x in p}:
        raise ValueError('E23 wording and measured rows disagree')
    for row in data.values():
        if set(row) != {'live', 'direct', 'cut'} or any(
            len(v) != 2 or not all(math.isfinite(y) for y in v) for v in row.values()
        ):
            raise ValueError('Invalid logit table')
    return data


class Live:
    """Local model with bounded frozen-prefix reuse. Never caches a bit decision or looks up a measured row.

    A score uses the selected bit and its symmetric control. Both use the same
    instruction. No candidate value from a different memory address is requested.
    """

    def __init__(self, device: str = 'cuda', capacity: int = 8):
        from collections import OrderedDict
        from operator import index
        from experiments.inlet_loop import Qwen, SELECTED, ALPHA

        self.capacity = index(capacity)
        if self.capacity < 0:
            raise ValueError('Negative prefix capacity')
        self._active = OrderedDict()
        self._backend = Qwen('BA', device=device)
        self._styles = SELECTED
        self._strength = ALPHA
        self.stats = {
            'lookups': 0,
            'cache_hits': 0,
            'encoded_prompts': 0,
            'encoded_tokens': 0,
            'prefix_bytes': 0,
            'decoder_rows': 0,
        }

    def clear(self) -> None:
        """Forget local text contexts. The frozen backbone and aggregate counters are retained."""
        self._active.clear()
        self.stats['prefix_bytes'] = 0

    def _contexts(self, text: str) -> tuple:
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Expected a nonempty instruction')
        self.stats['lookups'] += 1
        if text in self._active:
            self.stats['cache_hits'] += 1
            self._active.move_to_end(text)
            return self._active[text][0]
        if len(self._active) >= self.capacity and self._active:
            _, (_, old) = self._active.popitem(last=False)
            self.stats['prefix_bytes'] -= old
        contexts = []
        size = 0
        for style in self._styles:
            contexts.append(self._backend.prepare([text], style))
            item = self._backend.totals.pop()
            self.stats['encoded_prompts'] += item['prompts']
            self.stats['encoded_tokens'] += item['tokens']
            size += item['kv']
        if self.capacity:
            self._active[text] = tuple(contexts), size
            self.stats['prefix_bytes'] += size
        return tuple(contexts)

    def score(self, text: str, bit: int, mode: str = 'live') -> float:
        """Return centered B (1) minus A (0) logit contrast for one observed input."""
        from operator import index
        import torch

        bit = index(bit)
        if bit not in (0, 1) or mode not in ('live', 'direct', 'cut'):
            raise ValueError('Expected bit 0 or 1 and mode live, direct or cut')
        with torch.no_grad():
            contexts = self._contexts(text)
            gain = (2 * bit - 1) * (self._strength if mode == 'live' else 0.0)
            total = 0.0
            for ctx in contexts:
                if mode == 'direct':
                    selected, opposite = ctx.endpoints[0, bit], ctx.endpoints[0, 1 - bit]
                else:
                    t = ctx.axis.new_tensor([gain, -gain])
                    pos = torch.zeros(2, dtype=torch.long, device=t.device)
                    selected, opposite = ctx.pulse(pos, t)
                    self.stats['decoder_rows'] += 2
                total += 0.5 * (float(selected) - float(opposite))
            value = total / len(contexts)
            if not math.isfinite(value):
                raise ArithmeticError('Nonfinite Qwen output')
            return value

    def __getitem__(self, text: str) -> dict[str, list[float]]:
        """Evaluate both sign choices for posterior or diagnostic use."""
        return {name: [self.score(text, b, name) for b in (0, 1)] for name in ('live', 'direct', 'cut')}
