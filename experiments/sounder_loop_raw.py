"""Pure native embeddings. No layer intervention, including the common channel."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import torch

from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.sounder_loop_order import VIEWS, NULLS, extract, chat
from experiments.sounder_loop_adapt import OUT as FIT, SEEDS, bank, educate, features, interventions
from experiments.sounder_loop_train import report
from mqr.studies.sounder_loop import simulator, predict
from mqr.studies.sounder_loop_fresh import WORDS, texts

OUT = FIT.with_name('sounder_loop_raw.json')


@torch.no_grad()
def encode() -> tuple[torch.Tensor, dict]:
    start = perf_counter()
    model, tok = load_frozen(DEFAULT_MODEL, 'cuda')
    tok.padding_side = 'left'
    initialized = perf_counter()
    n = 0
    blocks = []
    words = list(NULLS) + texts()
    for i in range(0, len(words), 4):
        prompts = [
            chat(tok, v.format(a=a, b=b, q=q))
            for q in words[i : i + 4]
            for v in VIEWS
            for a, b in (('earlier', 'later'), ('later', 'earlier'))
        ]
        data = tok(prompts, padding=True, return_tensors='pt', add_special_tokens=False).to('cuda')
        mask = data.attention_mask
        n += int(mask.sum())
        pos = (mask.cumsum(1) - 1).masked_fill(mask == 0, 0)
        y = (
            model.model(**data, position_ids=pos, use_cache=False)
            .last_hidden_state[:, -1]
            .reshape(4, len(VIEWS), 2, 1024)
        )
        delta = y[:, :, 0] - y[:, :, 1]
        blocks.append(torch.stack((y.mean(-2), delta, delta), 2))
    rows = torch.cat(blocks)
    x = extract(rows[: len(NULLS)], rows[len(NULLS) :]).cpu()
    return x, dict(
        tokens=n,
        peak=torch.cuda.max_memory_allocated(),
        init=initialized - start,
        seconds=perf_counter() - initialized,
    )


def main() -> None:
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.78)
    x, cost = encode()
    test = simulator(False, WORDS, SEEDS, 26407)
    late = simulator(True, WORDS, SEEDS).subset(slice(0, 64))
    results = {}
    for kind in ('end', 'static'):
        f = features(x, kind)
        data, w = educate(f, interventions(), late, test)
        hard = report(predict((bank(f, w) > 0.5).double(), test), test)
        results[kind] = dict(soft=data['final'], hard=hard)
        print(
            kind,
            *(
                round(results[kind][s]['means'][m] * 100, 3)
                for s in ('soft', 'hard')
                for m in ('natural', 'quartet')
            ),
        )
    OUT.write_text(
        json.dumps(
            dict(source=sha256(FIT.read_bytes()).hexdigest(), cost=cost, runs=results), allow_nan=False
        )
        + '\n'
    )
    print(cost)


if __name__ == '__main__':
    main()
