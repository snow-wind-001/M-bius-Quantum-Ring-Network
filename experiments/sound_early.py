"""E18 follow-up: transfer verified private address meanings to an early MLP."""
from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch

from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.relay_consolidate import chat
from experiments.sound_lora import SEEDS, PLAY, DATA, ROOT, WORDS, Engine, texts, FORMS
from experiments.sound_margin import PLAN
from mqr.studies.sound_lora import Retained, install

OUT = DATA/'sound_early.json'
STORE = ROOT/'.external/sound_early.npz'
EXTRA = (
    'A Go player refers to move number {}. Return this number alone.',
    'How many moves back? My note says {} moves back. Answer with one digit.',
    'The reference number is {}. Please repeat the number, nothing else.',
    'Move index: {}. Return only the digit.',
    'Find the number in "history number {}". Output only that number.',
    'Read my Go reference. I wrote {} moves ago. Answer as a digit.',
)
NEG = ('Describe a {} in one word.', 'Spell the first letter of {}.', 'What is a {}?')


def encoded_forms(tok) -> tuple:
    """Single alternative tokenization of a named span. No teacher digit used for alignment."""
    ids = []
    spans = []
    for template in (*FORMS[:4],*EXTRA[:3]):
        for w in WORDS:
            vals = [tok.encode(chat(tok,template.format(a)),add_special_tokens=False) for a in (w,'7')]
            a,b = vals
            start = next(i for i,(x,y) in enumerate(zip(a,b)) if x!=y)
            stop = len(a)-next(i for i,(x,y) in enumerate(zip(a[::-1],b[::-1])) if x!=y)
            if not 1<=stop-start<=2 or len(b)-len(a)+stop-start>2:
                raise ValueError('Unexpected code segmentation')
            ids.append(a)
            spans.append(list(range(start,stop)))
    return ids,spans


def first(model, ids: list, pad: int) -> tuple:
    """Extract the first MLP input and the actual residual after the first decoder block."""
    width = max(map(len,ids))
    dev = model.device
    tok = torch.tensor([r+[pad]*(width-len(r)) for r in ids],device=dev)
    mask = torch.arange(width,device=dev)[None,:]<torch.tensor(list(map(len,ids)),device=dev)[:,None]
    captured = []
    handle = model.model.layers[0].mlp.down_proj.register_forward_pre_hook(
        lambda _,args: captured.append(args[0].clone()))
    try:
        h = model.model(input_ids=tok,attention_mask=mask.long(),output_hidden_states=True,
                        use_cache=False).hidden_states[1]
    finally:
        handle.remove()
    return captured[0],h,mask


def dictionary(model: Engine) -> tuple:
    """Use unlabelled name inventory; derive source features without knowing personal bindings."""
    tok = model.tokenizer
    ids,spans = encoded_forms(tok)
    pad = tok.pad_token_id
    x,z,mask = first(model.model,ids,pad)
    non_name = mask.clone()
    groups = {}
    indices = []
    for i,span in enumerate(spans):
        for j in span:
            key = i%8,len(span)-1-span.index(j)
            indices.append((i,j,groups.setdefault(key,len(groups))))
            non_name[i,j] = False
    u,v,col = map(list,zip(*indices))
    slots = torch.tensor(col,device=x.device)
    design = torch.nn.functional.one_hot(slots,len(groups)).double()
    # Remove components on representative unrelated tokens before solving.
    protect = [tok.encode(chat(tok,s),add_special_tokens=False) for s in texts()[80:96]]
    bank,_,keep = first(model.model,protect,pad)
    anchor = torch.cat([bank[keep],x[non_name][::9]])
    state = Retained.begin(anchor.cpu(),len(groups))
    right = state.proposal(x[u,v].cpu(),design.cpu()).right.to(model.device).float()
    effects = []
    for digit in model.digits:
        rows = [list(a) for a in ids]
        for i,span in enumerate(spans):
            rows[i][span[-1]] = digit
            if len(span)>1:
                rows[i][span[0]] = tok.encode(' ',add_special_tokens=False)[0]
        _,target,_ = first(model.model,rows,pad)
        diff = (target[u,v]-z[u,v]).double()
        effects.append(((design.T @ diff)/design.sum(0)[:,None]).float().T)
    return right,torch.stack(effects),groups,len(anchor)


def native(engine, prompts: list) -> torch.Tensor:
    tok,model = engine.tokenizer,engine.model
    out = []
    for j in range(0,len(prompts),16):
        seq = tok([chat(tok,s) for s in prompts[j:j+16]],return_tensors='pt',padding=True,
                  add_special_tokens=False).to(model.device)
        mask = seq.attention_mask
        pos = (mask.long().cumsum(1)-1).masked_fill(mask==0,0)
        z = model.model(**seq,position_ids=pos,use_cache=False).last_hidden_state[:,-1]
        out.append(model.lm_head(z))
    return torch.cat(out)


@torch.no_grad()
def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(18001)
    start = perf_counter()
    engine = Engine('cuda')
    right,delta,groups,n = dictionary(engine)
    prompts = [t.format(w) for t in EXTRA+NEG for w in WORDS]
    ref = native(engine,prompts)
    rows,bank = {},[]
    data = json.loads(PLAY.read_text())['cyclic']
    print(len(groups),n,flush=True)
    for seed in SEEDS:
        record = data[str(seed)]['shared']['drafts'][1]
        left = torch.zeros_like(delta[0])
        for (k,sub),i in groups.items():
            if WORDS[k] in record:
                left[:,i] = delta[record[WORDS[k]],:,i]
        mlp = engine.model.model.layers[0].mlp
        prev = install(mlp,right,left)
        try:
            logits = native(engine,texts()+prompts)
        finally:
            mlp.down_proj = prev
        row = engine.summary(logits[:128],record,[],None)
        row['pass_gate'] = False  # one-shot counterfactual, no sequential consistency gate
        row['extra'] = [engine.digits.index(i) if i in engine.digits else -1
                        for i in logits[128:176].argmax(1).tolist()]
        row['neg_flips'] = int((ref[48:].argmax(1)!=logits[176:].argmax(1)).sum())
        rows[seed] = row
        bank.append(left.cpu().numpy())
        if seed%8==0:
            print(seed,row['fit'],row['dev'],flush=True)
    np.savez(STORE,seeds=SEEDS,right=right.cpu().numpy(),left=np.stack(bank))
    out = dict(plan=sha256(PLAN.read_bytes()).hexdigest(),source=sha256(PLAY.read_bytes()).hexdigest(),
               archive=sha256(STORE.read_bytes()).hexdigest(),rows=rows,seconds=perf_counter()-start,
               anchors=n,rank=len(groups),base_extra=ref[:48].argmax(1).tolist(),peak=torch.cuda.max_memory_allocated())
    OUT.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
