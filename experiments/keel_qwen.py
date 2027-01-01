"""Frozen Qwen language front end. Only instruction text reaches the model."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.bridge_minicpm import token_pair
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/'.external/keel_lang.npz'
OUTPUT = ROOT/'analysis/results/keel_qwen.json'
PLAN = ROOT/'analysis/keel_plan.md'
# Each row contains two separate requests. Pairing and polarity are private to the evaluator.
REQUESTS = (
    ('Pick the closer location.', 'Pick the more distant location.'),
    ('Play near the indicated stone.', 'Play far from the indicated stone.'),
    ('Minimize the gap.', 'Maximize the gap.'),
    ('Bring the stones together.', 'Spread the stones apart.'),
    ('I want as little separation as possible.', 'I want as much separation as possible.'),
    ('Avoid the point that is farther away.', 'Avoid the point that is nearer.'),
    ('Play right up against my mark if you can.', 'Keep well clear of my mark if you can.'),
    ('Favor proximity.', 'Favor distance.'),
    ('尽量靠近我标的位置。','尽量远离我标的位置。'),
    ('落在离它更近的一处。','落在离它更远的一处。'),
    ('不要选距离更大的那个点。','不要选距离更小的那个点。'),
    ('两者越接近越好。','两者越分散越好。'),
)
WORDS = ('juniper','moth','wind','arch','river','clay','hill','pool')


def prompts(text: str) -> tuple[str,str]:
    if not text.strip() or len(text)>300:
        raise ValueError('Provide 1 to 300 characters')
    labels = ('a smaller distance', 'a larger distance')
    return tuple('A Go player is choosing between two legal moves. '
                 f'The instruction is "{text}" What does the player want?\n'
                 f'A. {a}\nB. {b}\nAnswer:' for a,b in (labels,labels[::-1]))


class Language:
    def __init__(self, device: str):
        self.model,self.tokenizer = load_frozen(DEFAULT_MODEL,device)
        self.tokenizer.padding_side = 'left'
        self.form, self.ids = token_pair(self.tokenizer,list(prompts('Place a stone.')))
        self.projection = torch.randn(1024,32,generator=torch.Generator().manual_seed(16001)).to(device)

    @torch.no_grad()
    def encode(self, texts: list[str]) -> tuple[np.ndarray,np.ndarray]:
        batch = [s for t in texts for s in prompts(t)]
        encoded = self.tokenizer(batch,return_tensors='pt',padding=True).to(self.model.device)
        mask = encoded.attention_mask
        pos = (mask.cumsum(1)-1).masked_fill(mask==0,0)
        z = self.model.model(**encoded,position_ids=pos,use_cache=False).last_hidden_state[:,-1]
        logits = z @ self.model.lm_head.weight[self.ids.tolist()].T
        margin = (logits[:,0]-logits[:,1]).reshape(-1,2)
        raw = (margin[:,0]-margin[:,1])*.5
        rep = (z @ self.projection).reshape(-1,2,32).mean(1)
        return raw.cpu().double().numpy(),rep.cpu().double().numpy()


def main() -> None:
    t = perf_counter()
    model = Language('cuda')
    texts = sorted({s for d in REQUESTS for s in d})
    start = perf_counter()
    rows = [model.encode(texts[i:i+6]) for i in range(0,len(texts),6)]
    margin, rep = [np.concatenate(g) for g in zip(*rows)]
    _, center = model.encode(['Place a stone.'])
    if not np.isfinite(rep).all() or not np.isfinite(margin).all():
        raise ArithmeticError('Nonfinite language activations')
    np.savez(CACHE, texts=texts, margin=margin, rep=rep, center=center[0])
    meta = dict(source=str(DEFAULT_MODEL.name),dimensions=list(rep.shape),
                plan=sha256(PLAN.read_bytes()).hexdigest(),cache=sha256(CACHE.read_bytes()).hexdigest(),
                torch=torch.__version__,device=torch.cuda.get_device_name(),
                parameters=sum(p.numel() for p in model.model.parameters()),tokens=model.form,
                peak=torch.cuda.max_memory_allocated(),init_s=start-t,encode_s=perf_counter()-start,
                raw=dict(zip(texts,margin.tolist())))
    OUTPUT.write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
    print(meta['cache'],meta['encode_s'],meta['peak'])


if __name__=='__main__':
    main()
