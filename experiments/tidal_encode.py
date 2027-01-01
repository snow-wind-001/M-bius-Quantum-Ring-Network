"""Write the decoded ring color into a real Qwen residual at a single marker."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.relay_consolidate import chat
from mqr.studies.tidal_words import CORPUS, OUT, ROOT, WORDS

NULLS = ('请阅读。', 'Read the request.', 'Instruction.', '当前指令。')
COLORS = ('White', 'Black', 'Unknown')
BLOCK = 10
CACHE = OUT / 'tidal_encode.npz'
INFO = OUT / 'tidal_encode.json'


def prompt(tokenizer, s: str, color: int) -> str:
    val = (f'We play Black in Go. Update a reference color according to the instruction.\n'
           f'Current reference color: {COLORS[color]}\n'
           f'Instruction: {s}\nWhat color is selected now? Answer White or Black.')
    return chat(tokenizer, val)


class Internal:
    """One [1024] intervention before decoder block 11. Only current turn is visible."""

    def __init__(self, device: str = 'cuda'):
        self.model, self.tok = load_frozen(DEFAULT_MODEL, device)
        self.tok.padding_side = 'left'
        self.ids = []
        for x in COLORS:
            ids = self.tok.encode(' '+x, add_special_tokens=False)
            assert len(ids) == 1
            self.ids.append(ids[0])
        self.answers = [self.tok.encode(t, add_special_tokens=False)[0] for t in COLORS[:2]]
        self.device, self.tokens = device, 0
        self.gains = []
        self.run(['']*3, [0, 1, 2], 'calibrate')

    @torch.inference_mode()
    def run(self, texts: list[str], states: list[int], mode: str) -> tuple:
        """Cache only state-specific responses for this sentence, never its map or label."""
        if mode not in ('calibrate', 'explicit', 'inject', 'neutral') or len(texts) != len(states):
            raise ValueError('Invalid conditional run')
        public = [2]*len(states) if mode in ('inject', 'neutral') else states
        prompts = [prompt(self.tok, s, k) for s, k in zip(texts, public)]
        data = self.tok(prompts, padding=True, add_special_tokens=False, return_tensors='pt').to(self.device)
        mask = data.attention_mask
        pos = (mask.cumsum(1)-1).masked_fill(mask == 0, 0)
        self.tokens += int(mask.sum())
        row = torch.arange(len(states), device=self.device)
        if mode == 'calibrate':
            diffs = (data.input_ids != data.input_ids[-1]).any(0).nonzero().flatten()
            assert len(diffs) == 1
            self.offset = int(pos[0, diffs[0]])
        col = mask.shape[1] - mask.sum(1) + self.offset
        assert data.input_ids[row, col].tolist() == [self.ids[i] for i in public]

        def transplant(_, args):
            hidden = args[0]
            marker = hidden[row, col]
            if mode == 'calibrate':
                self.code = marker.clone()
            elif mode == 'inject':
                if not torch.allclose(marker, self.code[2].expand_as(marker), atol=2.e-4, rtol=1.e-3):
                    raise ValueError('Marker at a different causal prefix')
                delta = self.code[states] - self.code[2]
                self.gains.extend((delta.norm(dim=1)/marker.norm(dim=1)).tolist())
                out = hidden.clone()
                out[row, col] += delta
                return (out,) + args[1:]

        handle = self.model.model.layers[BLOCK].register_forward_pre_hook(transplant)
        try:
            u = self.model.model(**data, position_ids=pos, use_cache=False).last_hidden_state[:, -1]
        finally:
            handle.remove()
        raw = self.model.lm_head(u)
        return u.cpu().numpy(), raw[:, self.answers].cpu().numpy(), raw.argmax(1).tolist()


def inputs() -> dict:
    return {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in (
        ROOT / 'analysis/tidal_plan.md', ROOT / 'mqr/studies/tidal_words.py',
        ROOT / 'experiments/bridge_qwen.py', ROOT / 'experiments/relay_consolidate.py',
        Path(__file__).resolve())}


def main() -> None:
    t = perf_counter()
    torch.set_num_threads(1)
    net = Internal()
    data, log = {}, {}
    start = perf_counter()
    for mode in ('inject', 'neutral', 'explicit'):
        n = 1 if mode == 'neutral' else 2
        tokens, tic = net.tokens, perf_counter()
        lines = [(x, i) for x in WORDS+NULLS for i in range(n)]
        buf = []
        for j in range(0, len(lines), 12):
            texts, colors = zip(*lines[j:j+12])
            buf.append(net.run(list(texts), list(colors), mode))
        u, logits, top = [np.concatenate(a) for a in zip(*buf)]
        data[mode] = u.reshape(-1, n, 1024)
        data[mode+'_raw'] = logits.reshape(-1, n, 2)
        data[mode+'_top'] = top.reshape(-1, n)
        log[mode] = dict(tokens=net.tokens-tokens, seconds=perf_counter()-tic, turns=len(lines))
        print(mode, log[mode], flush=True)
    if CACHE.exists():
        with np.load(CACHE, allow_pickle=False) as old:
            for k, x in data.items():
                np.testing.assert_allclose(old[k], x, atol=2.e-4, rtol=1.e-4)
        assert json.loads(INFO.read_bytes())['inputs'] == inputs()
        return
    np.savez_compressed(CACHE, **data)
    info = dict(arms=log, tokens=net.tokens, corpus=CORPUS, inputs=inputs(), colors=net.answers,
                ratio=[min(net.gains), max(net.gains)], load=start-t, total=perf_counter()-t,
                peak=torch.cuda.max_memory_allocated(), gpu=torch.cuda.get_device_name(),
                version=str(torch.__version__), cache=sha256(CACHE.read_bytes()).hexdigest())
    INFO.write_text(json.dumps(info, allow_nan=False)+'\n')
    print(info)


if __name__ == '__main__':
    main()
