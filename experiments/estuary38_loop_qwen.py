"""Ephemeral Qwen3 penultimate-token cache and live last-token responses."""
from __future__ import annotations

from time import perf_counter

import torch
from torch.nn import functional as F

from experiments.bridge_minicpm import sha256
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from mqr.studies.berth_dialog import VALUE
from mqr.studies.relay_feedback import Segment, START, LAST
from mqr.studies.estuary38_loop_woz import Readout


def prompt(text: str, reverse: bool) -> str:
    options = ['a date, time, or size','an item, service, place, or preference']
    a,b = options[::-1] if reverse else options
    return (f'Customer: {text.replace("<|","< |")}\nWhich detail did the customer supply?\n'
            f'A. {a}\nB. {b}\nReply A or B.')


def prefix_batch(backend, tokenizer, prompts: list) -> Segment:
    """Restrict the cache to necessary keys for the second event, never allocate full corpus states."""
    longest = max(len(x) for x in tokenizer(prompts).input_ids)
    bank = None
    n = len(prompts)
    for s in range(0,n,8):
        sub = Segment.build(backend,tokenizer,prompts[s:s+8],LAST)
        if bank is None:
            model_dim = sub.x.shape[-1]
            buf = {}
            for j,kv in sub.prefix.items():
                buf[j] = tuple(z.new_zeros((n,z.shape[1],longest-1,z.shape[-1])) for z in kv)
            bank = Segment(sub.x.new_empty((n,model_dim)),sub.mask.new_zeros((n,1,1,longest)),
                           sub.positions.new_empty((n,1)),buf,sub.ref.new_empty((n,model_dim)),LAST)
        tail = slice(s,s+len(sub.x))
        pad = longest-sub.mask.size(-1)
        bank.x[tail],bank.positions[tail],bank.ref[tail] = sub.x,sub.positions,sub.ref
        bank.mask[tail,:,:,pad:] = sub.mask
        for j,kv in sub.prefix.items():
            for z,u in zip(bank.prefix[j],kv):
                z[tail,:,pad:] = u
        del sub
    return bank


class Qwen:
    """Intervene at layer 10, with frozen layer-11–28 and native A/B head."""
    def __init__(self, text: list, seconds: list) -> None:
        started = perf_counter()
        self.base,tok = load_frozen(DEFAULT_MODEL,'cuda')
        if any(p.requires_grad for p in self.base.parameters()):
            raise RuntimeError('Unfrozen parameters')
        tok.padding_side = 'left'
        template = tok.apply_chat_template([dict(role='user',content='SUBJECT')],tokenize=False,
                                           add_generation_prompt=True,enable_thinking=False)
        ids = tok.encode('A',add_special_tokens=False)+tok.encode('B',add_special_tokens=False)
        if len(ids)!=2:
            raise RuntimeError('Expected two single tokens')
        self.ab = self.base.lm_head.weight[ids[0]]-self.base.lm_head.weight[ids[1]]
        questions = [template.replace('SUBJECT',prompt(t,r)) for r in (False,True) for t in text]
        second = torch.tensor(seconds,device='cuda')
        self.segment = prefix_batch(self.base.model,tok,[questions[i] for i in seconds])
        self.link = torch.full((len(text),),-1,device='cuda')
        self.link[second] = torch.arange(len(second),device='cuda')
        self.rate = torch.ones(len(text),device='cuda')
        self.cap = torch.ones_like(self.rate)
        self.cap[second] = .08*self.segment.x.norm(dim=1)
        # Reference calculations also include the non-intervened prompts and swapped alternatives.
        out = []
        tokens = 0
        with torch.no_grad():
            for j in range(0,len(questions),12):
                b = tok(questions[j:j+12],padding=True,return_tensors='pt').to('cuda')
                mask = b.attention_mask
                pos = (mask.cumsum(1)-1).masked_fill(mask==0,0)
                tokens += int(mask.sum())
                h = self.base.model(input_ids=b.input_ids,attention_mask=mask,position_ids=pos,
                                    use_cache=False,output_hidden_states=False,return_dict=True)
                out.append(h.last_hidden_state[:,-1]@self.ab)
        first,reverse = torch.cat(out).chunk(2)
        gradients,refs = [],[]
        for ii in torch.arange(len(second),device='cuda').split(12):
            dx = torch.zeros_like(self.segment.x[ii],requires_grad=True)
            z = self.segment.forward(self.base.model,ii,dx)@self.ab
            g, = torch.autograd.grad(z.sum(),dx)
            gradients.append(g)
            refs.append(z.detach())
        g = torch.cat(gradients)
        self.rate[second] = g.norm(dim=1)
        self.direction = F.normalize(g)
        self.zero = torch.cat(refs)
        error = float((first[second]-self.zero).abs().max())
        ref = float((self.segment.ref@self.ab-self.zero).abs().max())
        if error>2.e-3 or ref>2.e-3 or not torch.isfinite(g).all() or g.norm(dim=1).min()<=0:
            raise ArithmeticError(('Qwen prefix consistency',error,ref))
        first[second] = self.zero
        self.query = .25*(first-reverse)
        self.cue = torch.tensor([1. if VALUE.search(t) else -1. for t in text],device='cuda')
        self.count = 0
        bank = sum(p.numel()*p.element_size() for kv in self.segment.prefix.values() for p in kv)
        self.stats = dict(prompts=len(questions),tokens=tokens,intervened=len(second),
                          prefix_bytes=bank,max_tokens=self.segment.mask.size(-1),
                          cache_error=error,reference_error=ref,params=sum(p.numel() for p in self.base.parameters()),
                          min_rate=float(self.rate[second].min()),max_rate=float(self.rate[second].max()),
                          gpu=torch.cuda.get_device_name(),model=sha256(DEFAULT_MODEL/'model.safetensors'),
                          seconds=perf_counter()-started)
        print('Frozen Qwen cache ready',self.stats,flush=True)

    def response(self, ids: torch.Tensor, magnitude: torch.Tensor) -> torch.Tensor:
        idx = self.link[ids]
        if (idx<0).any():
            raise ValueError('Nonexistent second event')
        self.count += len(idx)
        batch = []
        for i,a in zip(idx.split(24),magnitude.split(24)):
            z = self.segment.forward(self.base.model,i,a[:,None]*self.direction[i])
            batch.append((z@self.ab)-self.zero[i])
        return torch.cat(batch)

    def reader(self) -> Readout:
        return Readout(self.query,self.cue,self.rate,self.cap,self)
