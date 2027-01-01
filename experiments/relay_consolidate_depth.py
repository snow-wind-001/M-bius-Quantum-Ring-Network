"""Extended development on paid data only. Compare question-first and history-first prompts."""
from pathlib import Path
import json

import numpy as np
import torch

from experiments import relay_consolidate as core


def question_first(tokenizer, moves: np.ndarray, text: str) -> list[str]:
    """Keep the whole question body and chronology, with an explicit one-token response."""
    content = text.split(' Answer A for yes')[0]
    rows = []
    for row in moves:
        history = ' '.join(f"{i+1}. {('Black', 'White')[i%2]} {core.COLS[p%10]}{p//10+1}"
                           for i, p in enumerate(row))
        rows.append(core.chat(tokenizer, content + '\n' + history +
                              '\nReply only A for yes or B for no.'))
    return rows


def main() -> None:
    path, device = core.setup()
    seed = 5101
    model, tokenizer = core.load_frozen(path, device)
    _, paid, _ = core.issue(seed)
    panel = paid[16:18]
    y = np.concatenate([r[-1] for r in panel])
    params = core.install(model, device, seed)
    initial = core.snapshot(params)
    output = {}
    for arm, formatter in [('original', core.formatted), ('first', question_first)]:
        core.restore(params, initial)
        cache, frozen = [], []
        for q, moves, signed in panel:
            texts = formatter(tokenizer, moves, core.QUESTIONS[q])
            ids = core.verify_answer_ids(tokenizer, texts[0])
            row, logits = core.cache_inputs(model, tokenizer, texts, device)
            cache.append(row)
            frozen.append(logits)
        labels = torch.tensor((y > 0).reshape(-1, 16), device=device, dtype=torch.float32)
        trained = core.optimize(model, params, cache, ids, labels, [0, 1]*128, device)
        with torch.no_grad():
            now = torch.cat([core.replay(model, r) for r in cache])
        output[arm] = dict(train=trained, frozen=core.grades(torch.cat(frozen), ids, y),
                           final=core.grades(now, ids, y))
        print(arm, trained['seconds'], output[arm]['frozen']['ab_top'], output[arm]['final']['full'],
              flush=True)
    core.restore(params, initial)
    output.update(sha256=core.sha256(Path(__file__)),
                  plan_sha256=core.sha256(core.ROOT / 'analysis/relay_consolidate_depth_plan.md'))
    (core.RESULTS / 'relay_consolidate_depth.json').write_text(json.dumps(output)+'\n')


if __name__ == '__main__':
    main()
