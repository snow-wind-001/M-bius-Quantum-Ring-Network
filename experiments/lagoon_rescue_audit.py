"""Verify predicted failure modes, joint optimum and real Qwen output for E24 student 24501."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import torch

from experiments.lagoon_fold import DATA, END, STEP, OFF, OUT, Engine, courses, task_index
from experiments.lagoon_rescue import Rescue, RESULT
from mqr.studies.sound_lora import Retained

AUDIT = OUT / 'lagoon_rescue_audit.json'


@torch.no_grad()
def main() -> None:
    torch.set_num_threads(1)
    start = perf_counter()
    student = 24501
    e = Rescue('cuda')
    old, aligned, exact = (Retained.begin(e.x[END : END + 16], 8) for _ in range(3))
    e.xx, e.yy, e.stats = [], [], []
    book = json.loads(DATA.read_text())['rows'][str(student)]['semantic']['ledger']
    tasks, _ = courses(student)
    previous, answers, report = [], [], []
    for j in range(6):
        idx, y = [], []
        for i in range(8 * j, 8 * j + 8):
            if book[i]['accepted']:
                idx.extend(task_index(tasks[i]))
                y.extend(q - a for q, a in zip(book[i]['q'], OFF))
        ids = idx + [i + STEP for i in idx]
        carried = e.x[ids].double() @ old.right.T
        base = old
        old = Engine.proposal(e, old, idx, y, 'protected')
        aligned = e.proposal(aligned, idx, y, 'protected')
        exact = e.proposal(exact, idx, y, 'margin')
        drift = (
            float((e.x[previous].double() @ (old.right - base.right).T).abs().max()) if previous else 0.0
        )
        previous.extend(ids)
        answers.extend(y + y)
        report.append(
            dict(
                inherited_rms=float(carried.square().mean().sqrt()),
                inherited_max=float(carried.abs().max()),
                old_drift=drift,
                old_norm=float(old.right.norm()),
                aligned_norm=float(aligned.right.norm()),
                margin_norm=float(exact.right.norm()),
            )
        )
    x = e.x[previous]
    goal = torch.cat(e.yy[1::2])
    joint = Retained.begin(e.x[END : END + 16], 8).proposal(x, goal)
    discrepancy = float((joint.right - exact.right).abs().max())
    vin = torch.arange(len(previous), device=e.x.device)
    token = [e.digits[k] for k in answers]
    base = e.head(e.norm(e.z[previous]))
    rms = (e.z[previous].square().mean(1) + e.norm.variance_epsilon).sqrt()
    gap = (base - base[vin, token, None]) * rms[:, None]
    threshold = (gap / e.slope[answers]).amax(1)
    defined = torch.cat(e.yy[::2])[vin, answers]
    predicted = defined < threshold
    native = e.score(aligned, previous)
    failed = native.argmax(1) != torch.tensor(token, device=x.device)
    correct = e.score(exact, previous)
    positive = correct[vin, token]
    correct[vin, token] = -torch.inf
    result = dict(
        source=sha256(RESULT.read_bytes()).hexdigest(),
        student=student,
        n=len(previous),
        blocks=report,
        joint_max_error=discrepancy,
        missed=int(failed.sum()),
        failure_prediction_errors=int((predicted != failed).sum()),
        actual_min_margin=float((positive - correct.amax(1)).min()),
        native=e.audit(exact),
        seconds=perf_counter() - start,
        peak=torch.cuda.max_memory_allocated(),
    )
    print(result)
    AUDIT.write_text(json.dumps(result, allow_nan=False, indent=1) + '\n')


if __name__ == '__main__':
    main()
