"""Frozen Qwen day planner. All finite controls measured before scoring."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import torch
from torch.nn import functional as F

from experiments.lagoon_loop_three import Language, Keys, controls, mix, chat
from mqr.studies.relay_feedback import Segment, START, LAST
from mqr.studies.sounder_loop_text import OUT, PLAN, SLOTS, digest, texts

LOCK = '31fdad628177e1c5aa15198ad67dec50439ee753802035e28f51bf17c007fd08'


def prompt(message: str, proposal: int, current: int, reverse: bool) -> str:
    """Time formatting and message are shared across controls."""
    options = [f'Keep {SLOTS[current]}', f'Change to {SLOTS[proposal]}']
    if reverse:
        options.reverse()
    return (
        f'An appointment is confirmed for {SLOTS[current]}. The receptionist now offers {SLOTS[proposal]} '
        f'on the same day instead.\nCustomer replies: "{message}"\n'
        'Follow the final decision of the customer, including any corrections. What should the receptionist do?\n'
        f'A. {options[0]}\nB. {options[1]}\nReply only A or B.'
    )


ROLES = (
    'Keep the current booking',
    'Accept the new proposal',
    'Take whichever is earlier',
    'Take whichever is later',
)


def classify(message: str, offset: int) -> str:
    opts = '\n'.join(f'{k}. {ROLES[(i+offset)%4]}' for i, k in enumerate('ABCD'))
    return (
        f'A receptionist offered a different appointment time. Customer: "{message}"\n'
        f'What is the customer asking for in the end?\n{opts}\nAnswer only A, B, C or D.'
    )


class Scheduler(Language):
    """One bank per appointment context. Only the injected final token is recomputed."""

    def __init__(self):
        super().__init__()
        # The output embedding is tied in this checkpoint.
        rows = [self.tokenizer.encode(c, add_special_tokens=False) for c in 'ABCD']
        assert all(len(ids) == 1 for ids in rows)
        # Language retains only blocks and A,B,C rows. Recover root vocabulary from tied embedding.
        self.abcd = self.base.embed_tokens.weight[[ids[0] for ids in rows]].detach()
        torch.testing.assert_close(self.abcd[:3], self.vocab)
        gen = torch.Generator().manual_seed(26000)
        self.sketch = (2 * torch.randint(2, (1024, 64), generator=gen).float() - 1).cuda() / 8
        self.aux_tokens = 0
        self.aux_prompts = 0

    @torch.no_grad()
    def role(self, items: list[str]) -> list[dict]:
        prompts = [chat(self.tokenizer, classify(s, i)) for s in items for i in range(4)]
        data = self.tokenizer(prompts, padding=True, return_tensors='pt', add_special_tokens=False).to(
            'cuda'
        )
        mask = data.attention_mask
        positions = (mask.cumsum(1) - 1).masked_fill(mask == 0, 0)
        self.aux_tokens += int(mask.sum())
        self.aux_prompts += len(prompts)
        h = self.base(**data, position_ids=positions, use_cache=False).last_hidden_state[:, -1]
        logits = (h @ self.abcd.T).reshape(len(items), 4, 4)
        scores = torch.stack([logits[:, i].roll(i, -1) for i in range(4)], 1).mean(1)
        # The emission scores plus a static hidden-state sketch give a cheap semantic comparator.
        feats = F.normalize(h.reshape(len(items), 4, -1).mean(1) @ self.sketch)
        return [dict(scores=a, key=b) for a, b in zip(scores.tolist(), feats.tolist(), strict=True)]

    @torch.no_grad()
    def intervene(self, seg: Segment, w: torch.Tensor) -> torch.Tensor:
        """[batch,controls,3] -> [batch,controls,1024]."""
        b, k, _ = w.shape
        x = mix(seg.x, w)[:, None]
        kv = Keys(seg, w)
        mask = seg.mask[:: w.shape[-1]].repeat_interleave(k, 0)
        pos = seg.positions[:: w.shape[-1]].repeat_interleave(k, 0)
        rope = self.base.rotary_emb(x, pos)
        for j in range(START, LAST):
            x = self.base.layers[j](
                x, attention_mask=mask, position_ids=pos, past_key_values=kv, position_embeddings=rope
            )
        self.pulses += len(x)
        return self.base.norm(x)[:, 0].reshape(b, k, -1)

    @torch.no_grad()
    def measure(self, items: list[tuple[str, int]], check: bool = False) -> tuple[list[dict], float]:
        prompts = [
            chat(self.tokenizer, prompt(s, p, c, o))
            for s, p in items
            for o in (False, True)
            for c in range(3)
        ]
        seg = Segment.build(self.base, self.tokenizer, prompts, LAST)
        for x in (seg.mask, seg.positions):
            if not torch.equal(x, x[::3].repeat_interleave(3, 0)):
                raise ValueError('Incompatible prefix lengths')
        self.tokens += int(seg.mask.sum())
        self.prompts += len(prompts)
        self.kv = max(
            self.kv, sum(z.numel() * z.element_size() for kv in seg.prefix.values() for z in kv)
        )
        ids = torch.arange(3, device='cuda').expand(2 * len(items), -1)
        live = self.intervene(seg, controls(ids))
        direct = seg.ref.reshape(len(ids), 3, -1)
        error = 0.0
        if check:
            exact = self.intervene(seg, controls(ids, 1.0))[:, 1:]
            error = float(((exact - direct) @ self.vocab[:2].T).abs().max())
            if error > 0.002:
                raise ValueError('Endpoint mismatch')
        # Controls 0,1,2,3,4,5,6 correspond to uniform, three live states, three direct endpoints.
        h = torch.cat((live, direct), dim=1)
        gap = (h @ (self.vocab[1] - self.vocab[0])).reshape(len(items), 2, 7)
        scores = (gap[:, 0] - gap[:, 1]) / 2
        sketches = h.reshape(len(items), 2, 7, -1).mean(1) @ self.sketch
        return [
            dict(score=a, hidden=b) for a, b in zip(scores.tolist(), sketches.tolist(), strict=True)
        ], error


def main() -> None:
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.78)
    if digest() != LOCK:
        raise ValueError('Corpus mismatch')
    start = perf_counter()
    model = Scheduler()
    ready = perf_counter()
    pairs = [(s, p) for s in texts() for p in range(3)]
    rows = {s: [] for s in texts()}
    worst = 0.0
    for i in range(0, len(pairs), 4):
        batch = pairs[i : i + 4]
        data, err = model.measure(batch, check=i == 0)
        worst = max(worst, err)
        for (s, _), v in zip(batch, data, strict=True):
            rows[s].append(v)
        if i % 48 == 0:
            print('contexts', i, perf_counter() - ready, flush=True)
    measured = perf_counter()
    aux = {}
    for i in range(0, 64, 4):
        group = texts()[i : i + 4]
        aux.update(zip(group, model.role(group), strict=True))
    done = perf_counter()
    result = dict(
        corpus=LOCK,
        plan=sha256(PLAN.read_bytes()).hexdigest(),
        model='Qwen3-0.6B',
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        cost=model.cost,
        init=ready - start,
        seconds=measured - ready,
        error=worst,
        aux_seconds=done - measured,
        aux_tokens=model.aux_tokens,
        aux_prompts=model.aux_prompts,
        rows=rows,
        aux=aux,
    )
    OUT.write_text(json.dumps(result, allow_nan=False, ensure_ascii=False) + '\n')
    print({k: v for k, v in result.items() if k not in ('rows', 'aux')})


if __name__ == '__main__':
    main()
