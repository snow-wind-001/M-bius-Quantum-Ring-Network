"""Open-world Qwen descriptors. No class option, demonstration or task list."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.relay_consolidate import chat
from mqr.studies.loom_words import CARDS, UNRELATED
from mqr.studies.tidal_words import OUT, ROOT

FILE = OUT/'loom_encode.npz'
META = OUT/'loom_encode.json'


def lock() -> dict:
    return {str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in (
        Path(__file__).resolve(), ROOT/'analysis/loom_plan.md', ROOT/'mqr/studies/loom_words.py',
        ROOT/'experiments/bridge_qwen.py',ROOT/'experiments/relay_consolidate.py')}


def scaled(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(1.e-10,np.linalg.norm(a,axis=-1,keepdims=True))


def describe(rows: np.ndarray, unrelated: np.ndarray) -> np.ndarray:
    """Center on unrelated commands and remove variation between generic prompts."""
    center = unrelated.mean(0)
    blocks = []
    for j in range(rows.shape[1]):
        x = rows[:,j]-center[j]
        b = np.linalg.svd(unrelated[:,j]-center[j],full_matrices=False)[2][:4]
        blocks.append(scaled(x - (x@b.T) @ b))
    return scaled(np.concatenate(blocks,axis=1))


class Encoder:
    """Current text in isolation, no task codebook and no future text statistics."""

    def __init__(self,device: str = 'cuda'):
        self.model, self.tok = load_frozen(DEFAULT_MODEL,device)
        self.device = device
        self.tok.padding_side = 'left'
        self.tokens = 0

    @torch.no_grad()
    def batch(self, lines: list[str]) -> np.ndarray:
        prompts = []
        for s in lines:
            prompts.extend([chat(self.tok,f'围棋中有一条提示「{s}」。用最简短的中文词或阿拉伯数字概括它关注的指标。'),
                chat(self.tok,f'In Go, name the exact quantity or number the coach means. Use a keyword or a number.\n{s}'),
                s])
        inp = self.tok(prompts,padding=True,add_special_tokens=False,return_tensors='pt').to(self.device)
        mask = inp.attention_mask
        self.tokens += int(mask.sum())
        pos = (mask.cumsum(1)-1).masked_fill(mask==0,0)
        captured = []
        def record(block, args):
            t = args[0]
            captured.append(t[:,-1].clone())
            captured.append((t*mask[...,None]).sum(1)/mask.sum(1,keepdims=True))
        handle = self.model.model.layers[19].register_forward_pre_hook(record)
        try:
            last = self.model.model(**inp,position_ids=pos,use_cache=False).last_hidden_state[:,-1]
        finally:
            handle.remove()
        vals = torch.stack([*captured,last],1).reshape(len(lines),3,3,-1)
        chosen = torch.cat((vals[:,:2,0],vals[:,:2,2],vals[:,2:,1]),1)
        return chosen.cpu().double().numpy()


def load() -> np.ndarray:
    info = json.loads(META.read_bytes())
    assert info['inputs']==lock() and info['hash']==sha256(FILE.read_bytes()).hexdigest()
    with np.load(FILE,allow_pickle=False) as z:
        return describe(z['raw'],z['reference'])


def main() -> None:
    t = perf_counter()
    torch.set_num_threads(1)
    e = Encoder()
    start = perf_counter()
    ref = e.batch(list(UNRELATED))
    raw = np.concatenate([e.batch(list(CARDS[i:i+8])) for i in range(0,len(CARDS),8)])
    seconds = perf_counter()-start
    if FILE.exists():
        np.testing.assert_allclose(load(),describe(raw,ref),atol=2e-5,rtol=1e-4)
        return
    np.savez_compressed(FILE,raw=raw,reference=ref)
    info = dict(inputs=lock(),hash=sha256(FILE.read_bytes()).hexdigest(),tokens=e.tokens,
                seconds=seconds,total=perf_counter()-t,peak=torch.cuda.max_memory_allocated(),
                parameters=sum(p.numel() for p in e.model.parameters()))
    META.write_text(json.dumps(info,allow_nan=False)+'\n')
    print(info)


if __name__=='__main__':
    main()
