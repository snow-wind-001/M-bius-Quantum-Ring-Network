"""Encode one utterance independently of category, paired wording or future vocabulary."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import torch
from torch.nn import functional as F

from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.relay_consolidate import chat
from mqr.studies.lagoon_loop import TEXTS, TABLE

PLAN = TABLE.parents[1] / 'lagoon_loop_plan.md'
PROMPTS = (
    'Message: "{text}"\nName the main topic of this message using just one English word.',
    'What field or activity is this about?\n"{text}"\nReply with one English noun only.',
    'Read the following request.\n"{text}"\nSuggest an English encyclopedia category. Use only one word.',
)
REFERENCE = ('I would like help with a question.', '我想请教一个问题。')


class Encoder:
    @torch.no_grad()
    def __init__(self, device: str = 'cuda'):
        self.net, self.tok = load_frozen(DEFAULT_MODEL, device)
        self.tok.padding_side = 'left'
        self.weight = F.normalize(self.net.lm_head.weight)
        self.tokens = 0
        self.reference = torch.stack([self._infer(REFERENCE, p).mean(0) for p in PROMPTS])

    def _infer(self, texts: tuple[str, ...], prompt: str) -> torch.Tensor:
        prompts = [chat(self.tok, prompt.format(text=s)) for s in texts]
        data = self.tok(prompts, padding=True, return_tensors='pt', add_special_tokens=False).to(
            self.net.device
        )
        mask = data.attention_mask
        pos = (mask.cumsum(1) - 1).masked_fill(mask == 0, 0)
        self.tokens += int(mask.sum())
        h = self.net.model(**data, position_ids=pos, use_cache=False).last_hidden_state[:, -1]
        return self.net.lm_head(h).softmax(-1).sqrt() @ self.weight

    @torch.no_grad()
    def encode(self, texts: tuple[str, ...]) -> torch.Tensor:
        z = torch.stack([self._infer(texts, p) for p in PROMPTS])
        return F.normalize(F.normalize(z - self.reference[:, None], dim=-1).mean(0).double())


def main() -> None:
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.78)
    start = perf_counter()
    model = Encoder()
    keys = {}
    # Sorting removes the generator's class order from the text backend.
    sentences = sorted(s for group in TEXTS for s in group)
    if len(set(sentences)) != 80:
        raise ValueError('Check text uniqueness')
    for j in range(0, len(sentences), 16):
        batch = tuple(sentences[j : j + 16])
        keys.update(zip(batch, model.encode(batch).cpu().tolist(), strict=True))
    report = dict(
        plan=sha256(PLAN.read_bytes()).hexdigest(),
        keys=keys,
        prompts=PROMPTS,
        reference=REFERENCE,
        model=DEFAULT_MODEL.name,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        tokens=model.tokens,
        seconds=perf_counter() - start,
        peak=torch.cuda.max_memory_allocated(),
    )
    TABLE.write_text(json.dumps(report, allow_nan=False, ensure_ascii=False) + '\n')
    print(report['seconds'], report['peak'], report['tokens'])


if __name__ == '__main__':
    main()
