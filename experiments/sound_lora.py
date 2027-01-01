"""Fit one real Qwen3 adapter per student from paid, verified Go address estimates."""
from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.relay_consolidate import chat
from experiments.sound_play import SEEDS, WORDS, OUT as PLAY, DATA, ROOT, course
from mqr.studies.sound_lora import Retained, install, residual

PLAN = ROOT/'analysis/sound_lora_plan.md'
STORE = ROOT/'.external/sound_lora.npz'
OUT = DATA/'sound_lora.json'
FORMS = (
    'In our Go lessons, how many moves back does the cue "{}" refer to? Answer with one digit from 1 to 8.',
    'Give only the history index (1-8) for my Go nickname "{}".',
    'One digit please. Which previous move do I mean by "{}" in our Go code?',
    'Our Go code uses 1 for most recent. Reply with the digit for {}.',
    'Recall the move number assigned to {}. Give me the digit only.',
    'Which move in my eight-move history is called "{}"? Respond with just its number.',
    'For Go move recall, print the single digit linked to the tag {}.',
    'I said {}. Count backwards from the latest stone, starting at 1. Return a number only.',
    '教练说“{}”时指倒数第几手？只回答一个数字。',
    '在我们的棋局里，代号 {} 对应最近八手中的哪一手？只输出阿拉伯数字。',
)
ANCHORS = (
    'Tell me a synonym for happy.', 'Translate red into French.', 'What is the capital of Italy?',
    'What is 15 minus 7?', 'Finish the list: apple, pear,', 'Describe a keyboard.',
    'Write the first ten letters of the alphabet.', 'Where is Lisbon?', 'How many hours are in a day?',
    'Explain the concept of force.', 'List three seasons.', 'What is the largest ocean?',
    '请描述一棵树。', '你好，今天天气如何？', '一星期有多少天？', '写一个关于雨的短句。',
)
CHECK = (
    'What is a mouse?', 'Which shape has three sides?', 'What comes after winter?',
    'Give the opposite of far.', 'How do clouds form?', 'What is the capital of Spain?',
    'Count to four.', 'What is the sum of 17 and 22?', 'How does a watch work?',
    'Which is smaller, 2 or 3?', 'Say hello in Spanish.', 'Is ice warm?',
    '写出大海的颜色。', '明天的前一天是什么？', '七加一等于几？', '请用一句话描述下棋。',
)
OTHER = (
    'Translate sun into Italian.', 'What are the colors of the rainbow?', 'Describe a hammer.',
    'What is half of 18?', 'What is the antonym of light?', 'What is the currency of Japan?',
    'What is 48 divided by 8?', 'The word forest has how many letters?',
    'How many players are in a game of Go?', 'Does a river flow downhill?',
    'Which Go stone plays first?', 'Name a tree that stays green.',
    '谁发明了电话？','请写出春天的下一季。','围棋有哪几种颜色的棋子？','算一下五乘五。',
)
ARMS = ('protected','free','permuted')


def texts() -> list:
    return [s.format(w) for s in FORMS for w in WORDS]+list(ANCHORS+CHECK+OTHER)


def inputs(model, tokenizer, strings: list, batch: int = 16) -> tuple:
    """Run the native dialogue template, recording true down_proj inputs and pre-norm states."""
    tokenizer.padding_side = 'left'
    prompts = [chat(tokenizer,s) for s in strings]
    x,z,ref = [],[],[]
    def hook(bucket):
        def capture(module,args):
            bucket.append(args[0][:,-1].clone())
        return capture
    hooks = [layer.register_forward_pre_hook(hook(buf)) for layer,buf in
             [(model.model.layers[-1].mlp.down_proj,x),(model.model.norm,z)]]
    try:
        for j in range(0,len(prompts),batch):
            toks = tokenizer(prompts[j:j+batch],padding=True,return_tensors='pt',
                             add_special_tokens=False).to(model.device)
            mask = toks.attention_mask
            positions = (mask.long().cumsum(1)-1).masked_fill(mask==0,0)
            h = model.model(**toks,position_ids=positions,use_cache=False).last_hidden_state[:,-1]
            ref.append(model.lm_head(h))
    finally:
        for h in hooks:
            h.remove()
    return tuple(torch.cat(v) for v in (x,z,ref))


def index(slots: list, start: int, end: int) -> list:
    return [8*j+i for j in range(start,end) for i in slots]


def gate(rows: dict) -> bool:
    return bool(rows['known']==8 and rows['fit']==32 and rows['dev']>=13 and rows['old_flips']==0
                and rows['anchor_gap']<=.01 and rows['check']['flips']<=1 and rows['check']['kl']<=.05)


def behavior(before: torch.Tensor, after: torch.Tensor) -> dict:
    u = before.log_softmax(1)
    diff = u-after.log_softmax(1)
    return dict(flips=int((before.argmax(1)!=after.argmax(1)).sum()),kl=float((u.exp()*diff).sum(1).mean()))


class Engine:
    def __init__(self, device: str):
        self.model,self.tokenizer = load_frozen(DEFAULT_MODEL,device)
        self.mlp = self.model.model.layers[-1].mlp
        self.x,self.z,self.base = inputs(self.model,self.tokenizer,texts())
        suffix = [self.tokenizer.encode(str(i),add_special_tokens=False) for i in range(1,9)]
        example = chat(self.tokenizer,texts()[0])
        if any(len(v)!=1 or self.tokenizer.encode(example+str(i+1))!=self.tokenizer.encode(example)+v
               for i,v in enumerate(suffix)):
            raise ValueError('Unexpected digit boundary')
        self.digits = [v[0] for v in suffix]
        self.norm = self.model.model.norm
        self.head = self.model.lm_head
        if (self.head(self.norm(self.z))-self.base).abs().max()>.001:
            raise ArithmeticError('Native reconstruction differs')
        self.left = F.normalize(self.head.weight[self.digits]*self.norm.weight,dim=1).T.contiguous()
        self.zero = Retained.begin(self.x[80:96],8)
        self.device = device

    def scores(self, factor: Retained, ids) -> torch.Tensor:
        return self.head(self.norm(residual(self.x[ids],self.z[ids],factor.right,self.left)))

    def train(self, data: dict, arm: str) -> tuple:
        known = [i for i,w in enumerate(WORDS) if w in data]
        target = [data.get(w,-1) for w in WORDS]
        if arm=='permuted':
            values = [target[i] for i in known]
            for i,v in zip(known,values[1:]+values[:1]):
                target[i] = v
        old,reference = [],None
        state = self.zero
        for slots in (known[:4],known[4:]):
            if not slots:
                continue
            ids = index(slots,0,4)
            y = [target[i%8] for i in ids]
            raw = residual(self.x[ids],self.z[ids],state.right,self.left)
            logits = self.head(self.norm(raw))
            pos = torch.arange(len(ids),device=self.device)
            digit = [self.digits[i] for i in y]
            gap = logits.max(1).values-logits[pos,digit]
            unit = (self.head.weight[digit]*self.norm.weight).norm(dim=1)
            # A scalar edit along the native target row. The gap is deliberately
            # measured against the entire vocabulary, not just competing digits.
            scale = (gap+10.)*raw.square().mean(1).sqrt()/unit
            coeff = raw.new_zeros(len(ids),8)
            coeff[pos,y] = scale
            state = state.proposal(self.x[ids],coeff,protect=arm!='free')
            if not old:
                old = ids
                reference = self.scores(state,ids).argmax(1)
        return state,old,reference

    def summary(self, logits, data, old, ref) -> dict:
        ids = logits.argmax(1).tolist()
        strings = self.tokenizer.convert_ids_to_tokens(ids[:80])
        pred = [self.digits.index(i) if i in self.digits else -1 for i in ids[:80]]
        target = [data.get(w,-2) for w in WORDS]
        def hits(a,b):
            return sum(v==target[i%8] for i,v in enumerate(pred[8*a:8*b]))
        summary = dict(known=len(data),fit=hits(0,4),dev=hits(4,6),
                       old_flips=int((ref!=logits[old].argmax(1)).sum()) if old else 0,
                       anchor_gap=float((logits[80:96]-self.base[80:96]).abs().max()),
                       check=behavior(self.base[96:112],logits[96:112]))
        summary['pass_gate'] = gate(summary)
        summary.update(pred=pred,other=behavior(self.base[112:],logits[112:]),
                       nondigit=sum(i<0 for i in pred),token0=strings[0])
        return summary

    def verify_native(self, factor: Retained, scores: torch.Tensor) -> dict:
        old = install(self.mlp,factor.right,self.left)
        try:
            _,_,direct = inputs(self.model,self.tokenizer,texts())
        finally:
            self.mlp.down_proj = old
        gap = float((direct-scores).abs().max())
        flips = int((direct.argmax(1)!=scores.argmax(1)).sum())
        if gap>.01 or flips:
            raise ArithmeticError(f'Adapter disagrees with native execution {gap}, {flips}')
        return dict(max_error=gap,flips=flips,inputs=len(direct))


@torch.no_grad()
def main() -> None:
    torch.manual_seed(18001)
    start = perf_counter()
    records = json.loads(PLAY.read_text())['cyclic']
    model = Engine('cuda')
    archive = []
    out = dict(plan=sha256(PLAN.read_bytes()).hexdigest(),source=sha256(PLAY.read_bytes()).hexdigest(),
               digits=model.digits,parameters=sum(p.numel() for p in model.model.parameters()),
               base=model.summary(model.base,{},[],None),rows={},setup_s=perf_counter()-start)
    for seed in SEEDS:
        data = records[str(seed)]['shared']['drafts'][1]
        result = {}
        for arm in ARMS:
            state,old,ref = model.train(data,arm)
            logits = model.scores(state,slice(None))
            row = model.summary(logits,data,old,ref)
            if arm=='protected':
                row['native'] = model.verify_native(state,logits)
                archive.append(state.right.float().cpu().numpy())
            result[arm] = row
        out['rows'][seed] = result
        if seed%8==0:
            print(seed,result['protected']['fit'],result['protected']['dev'],flush=True)
    STORE.parent.mkdir(exist_ok=True)
    np.savez(STORE,seeds=SEEDS,left=model.left.cpu().numpy(),right=np.stack(archive))
    out.update(peak=torch.cuda.max_memory_allocated(),seconds=perf_counter()-start,
               archive=sha256(STORE.read_bytes()).hexdigest())
    OUT.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
