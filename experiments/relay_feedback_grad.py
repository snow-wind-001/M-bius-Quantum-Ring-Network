"""Independent directional check on the first committed window, no optimizer."""
import json
import torch
import numpy as np
from torch.nn import functional as F
from experiments.bridge_minicpm import EVENT_TEXT, RESULTS, token_pair
from experiments.bridge_prompts import QUESTIONS
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from mqr.studies.bridge_board import Drill
from mqr.studies.relay_feedback import Engine, Relay


def main() -> None:
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    m, t = load_frozen(DEFAULT_MODEL, "cuda")
    _, ab = token_pair(t, QUESTIONS[:12])
    engine = Engine(m, t, EVENT_TEXT, QUESTIONS[:12], ab.tolist())
    student = Relay(5601).cuda()
    drill = Drill(5601)
    for _ in range(8):
        drill.draw()
    moves = drill.draw()
    ids = torch.tensor(moves, device="cuda")

    def predict() -> torch.Tensor:
        state = student.events(engine, ids, "live")[0]
        return engine.answer(student.score(state, engine.context[0]), 0)

    logits = predict()
    actions = 1-2*logits.detach().argmax(1).cpu().numpy()
    correct = drill.act(moves, actions, 0)
    labels = torch.as_tensor(np.where(correct, actions, -actions) < 0, device="cuda").long()
    loss = F.cross_entropy(logits, labels)
    grad, = torch.autograd.grad(loss, student.mapping)
    slope = float(grad.norm())
    initial = student.mapping.detach().clone()
    records = []
    with torch.no_grad():
        for step in (.1, .03, .01):
            sides = []
            for sign in (1, -1):
                student.mapping.copy_(initial + sign*step*grad/slope)
                sides.append(float(F.cross_entropy(predict(), labels)))
            derivative = (sides[0]-sides[1])/(2*step)
            records.append(dict(step=step, derivative=derivative,
                                relative_error=abs(derivative-slope)/slope))
    report = dict(seed=5601, loss=float(loss.detach()), directional_slope=slope, checks=records)
    print(report)
    (RESULTS / "relay_feedback_grad.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
