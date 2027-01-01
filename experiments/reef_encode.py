"""Calibrate a frozen Qwen3-0.6B language key independently of the teaching order."""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch

from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.buoyant_rotate import Reader, chat
from experiments.shoal_loop_views import NULLS, calibration, directions, pool
from mqr.studies.buoyant_words import OUT, ROOT
from mqr.studies.reef_words import WORDS

FILE = OUT/'reef_encode.json'
FORMS = (
    '黑方正要落子，刚才是白方落子。下列要求指的是倒数第几手棋？最后一步是第一手。仅写数字。\n{}',
    'We play Black next in Go. The last move was White. Count both colors. '
    'Which ply is meant? Count from the end starting with 1. Give the number.\n{}',
    '黑棋是己方，白棋是对方。用一个词回答，指令指向哪方的棋子？\n{}',
    'Our stones are black. The opponent plays white. Name the color of the stone referred to.\n{}',
)


class Encoder:
    """Use a fixed neutral projection, no population fit and no per-pupil weight changes."""

    @torch.no_grad()
    def __init__(self, device: str = 'cuda'):
        self.net,self.tok = load_frozen(DEFAULT_MODEL,device)
        self.reader = Reader(self.net,self.tok)
        self.tokens = 0
        self.ref = calibration(torch.cat([self.raw(NULLS[i:i+4]) for i in range(0,len(NULLS),4)],1))
        self.neutral = self.tokens

    def raw(self, texts: tuple) -> torch.Tensor:
        prompts = [chat(self.tok,f.format(t)) for f in FORMS for t in texts]
        data = self.tok(prompts,padding=True,return_tensors='pt',add_special_tokens=False).to(self.net.device)
        mask = data.attention_mask
        pos = (mask.cumsum(1)-1).masked_fill(mask==0,0)
        self.tokens += int(mask.sum())
        return self.net.model(**data,position_ids=pos,use_cache=False).last_hidden_state[:,-1].reshape(
            len(FORMS),len(texts),-1).clone()

    @torch.no_grad()
    def encode(self, text: str) -> list:
        # Identical call shape in the classroom and in the experiment.
        _,z = directions(self.raw((text,)),self.ref)
        return [pool(z)[0].cpu().tolist(),self.reader.predict(2,text)[0]]


def digest(paths: list) -> dict:
    return {str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in paths}


def inputs() -> dict:
    return digest([Path(__file__).resolve(),ROOT/'analysis/reef_plan.md',ROOT/'mqr/studies/reef_words.py',
                   *[ROOT/'experiments'/f'{f}.py' for f in ('bridge_qwen','buoyant_rotate',
                                                              'shoal_loop_views','relay_consolidate')]])


def main() -> None:
    torch.set_num_threads(1)
    h = inputs()
    start = perf_counter()
    model = Encoder()
    ready = perf_counter()-start
    rows = {t:model.encode(t) for t in WORDS}
    elapsed = perf_counter()-start
    assert inputs()==h
    data = dict(inputs=h,rows=rows,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                parameters=sum(p.numel() for p in model.net.parameters()),setup=ready,seconds=elapsed,
                tokens=model.tokens,neutral=model.neutral,options=model.reader.tokens,
                peak=torch.cuda.max_memory_allocated())
    print({k:v for k,v in data.items() if k not in ('rows','inputs')})
    if FILE.exists():
        old = json.loads(FILE.read_text())
        assert old['inputs']==h and old['rows']==rows
    else:
        FILE.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
