"""E25 fixed zero-label calibrator. No input-population statistics at inference."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import torch
from torch.nn import functional as F

from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.lagoon_loop import PROMPTS, chat
from experiments.shoal_loop import LOCK, corpus
from mqr.studies.shoal_loop import TABLE

PLAN = TABLE.parents[1] / 'shoal_loop_direction_plan.md'
OUT = TABLE.with_name('shoal_loop_views.json')
VIEWS = (
    *PROMPTS,
    '请只用一个中文词概括下句的主题。\n{text}',
    '将这段话归入最贴切的知识领域，只输出这个领域的中文名称。\n{text}',
    'Text: {text}\nTopic in English:',
    '短句：{text}\n主题：',
)
NULLS = (
    'I would like help with a question.',
    '我想请教一个问题。',
    'Anything else?',
    '还有别的办法吗？',
    'Please try again.',
    '能不能再说一遍？',
    'Where do I start?',
    '这件事先放一放。',
    'Here is my request.',
    '其实不太确定。',
    'What about yesterday?',
    '要等多长时间？',
    'Did anyone notice?',
    '让我想一想。',
    'I am still waiting for a reply.',
    '请给我一点时间。',
    'These details matter.',
    '重点是什么？',
    'A short answer will do.',
    '我没听明白。',
    'We can discuss that later.',
    '这事我知道。',
    'Almost there.',
    '好了，谢谢。',
    'Now I understand.',
    '现在开始吧。',
    'Are both of them ready?',
    '已经说过好几回了。',
    'This is hard to explain.',
    '我想再确认一下。',
    'Could you be more specific?',
    '应该不会吧。',
)
RANK = 6


def calibration(neutral: torch.Tensor, rank: int = RANK) -> tuple[torch.Tensor, torch.Tensor]:
    """Return [views,1,d] center and [views,rank,d] orthonormal rows."""
    if not 0 <= rank < min(neutral.shape[-2:]):
        raise ValueError('rank must be smaller than both dimensions')
    x = neutral.double()
    center = x.mean(-2, keepdim=True)
    basis = torch.linalg.svd(x - center, full_matrices=False).Vh[..., :rank, :]
    return center, basis


def directions(
    x: torch.Tensor, params: tuple[torch.Tensor, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project independent examples [views,batch,d] using fixed neutral statistics."""
    center, basis = params
    y = x.double() - center
    return F.normalize(y, dim=-1), F.normalize(y - (y @ basis.mT) @ basis, dim=-1)


def pool(z: torch.Tensor) -> torch.Tensor:
    return F.normalize(z.mean(0), dim=-1)


class ViewEncoder:
    """Seven views of a frozen LM. The vocabulary table is independent of the task."""

    @torch.no_grad()
    def __init__(self, device: str = 'cuda'):
        self.net, self.tok = load_frozen(DEFAULT_MODEL, device)
        self.tok.padding_side = 'left'
        self.weight = F.normalize(self.net.lm_head.weight)
        self.tokens = 0
        refs = [self._raw(NULLS[i : i + 16]) for i in range(0, len(NULLS), 16)]
        self.ref = [calibration(torch.cat(blocks, dim=1)) for blocks in zip(*refs, strict=True)]
        self.ref_tokens = self.tokens

    def _raw(self, texts: tuple[str, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        vectors = []
        states = []
        for j, form in enumerate(VIEWS):
            seq = [form.format(text=s) for s in texts]
            if j < 5:
                seq = [chat(self.tok, s) for s in seq]
            data = self.tok(seq, padding=True, return_tensors='pt', add_special_tokens=False).to(
                self.net.device
            )
            mask = data.attention_mask
            pos = (mask.cumsum(1) - 1).masked_fill(mask == 0, 0)
            self.tokens += int(mask.sum())
            h = (
                self.net.model(**data, position_ids=pos, use_cache=False)
                .last_hidden_state[:, -1]
                .clone()
            )
            vectors.append(self.net.lm_head(h).softmax(-1).sqrt() @ self.weight)
            states.append(h)
        return torch.stack(vectors), torch.stack(states)

    @torch.no_grad()
    def variants(self, texts: tuple[str, ...]) -> dict[str, torch.Tensor]:
        x, h = self._raw(texts)
        centered, clean = directions(x, self.ref[0])
        _, hidden = directions(h, self.ref[1])
        return dict(
            multi=pool(clean),
            three=pool(clean[:3]),
            centered=pool(centered),
            compact=pool(clean[5:]),
            hidden=pool(hidden),
        )

    def encode(self, texts: tuple[str, ...]) -> torch.Tensor:
        """Return the locked primary candidate, [batch,1024] unit vectors."""
        return self.variants(texts)['multi']


def main() -> None:
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.78)
    texts = corpus()
    assert not set(NULLS).intersection(texts)
    start = perf_counter()
    model = ViewEncoder()
    torch.cuda.synchronize()
    setup = perf_counter() - start
    part = {}
    for i in range(0, len(texts), 16):
        for k, v in model.variants(tuple(texts[i : i + 16])).items():
            part.setdefault(k, []).append(v.cpu())
    embeddings = {k: torch.cat(v) for k, v in part.items()}
    elapsed = perf_counter() - start
    tokens = model.tokens
    for x in embeddings.values():
        assert x.shape == (128, 1024) and (x.norm(dim=-1) - 1).abs().max() < 1e-10
    isolated = model.encode((texts[0],)).cpu()[0]
    main_keys = embeddings.pop('multi')
    report = dict(
        plan=sha256(PLAN.read_bytes()).hexdigest(),
        corpus=LOCK,
        model=DEFAULT_MODEL.name,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        precision=str(model.weight.dtype),
        tokens=tokens,
        calibration_tokens=model.ref_tokens,
        calibration_seconds=setup,
        seconds=elapsed,
        peak=torch.cuda.max_memory_allocated(),
        singleton_tokens=model.tokens - tokens,
        singleton_abs=float((isolated - main_keys[0]).abs().max()),
        singleton_cos=float(isolated @ main_keys[0]),
        prompts=VIEWS,
        neutral=NULLS,
        rank=RANK,
        order=texts,
        keys=dict(zip(texts, main_keys.tolist(), strict=True)),
        grams={k: (x @ x.T).tolist() for k, x in embeddings.items()},
    )
    OUT.write_text(json.dumps(report, allow_nan=False, ensure_ascii=False) + '\n')
    print({k: v for k, v in report.items() if isinstance(v, (int, str, float))})


if __name__ == '__main__':
    main()
