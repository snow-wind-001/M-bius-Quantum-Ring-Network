"""Development grid used before locking the Qwen study. Only seeds 5101..5104."""
from pathlib import Path

import numpy as np

from mqr.studies.bridge_board import Drill, labels
from mqr.studies.bridge_student import Language, Student


def main() -> None:
    panels = []
    for seed in range(5101, 5105):
        drill = Drill(seed)
        panels.append((seed, drill, np.vstack([drill.draw() for _ in range(8)]),
                       [[drill.draw() for _ in range(n)] for n in (16, 16, 4, 4)]))
    for width in (20, 8, 40, 12):
        lm = Language.load(Path(".external/bridge_qwen.npz"), width)
        for old in (64, 128, 256):
            cv = []
            for seed, drill, panel, batches in panels:
                for ax in [0, 1]:
                    student = Student(lm)
                    qs = [2*ax, 2*ax+1, 8+ax+2*(seed % 2), 10+ax-2*(seed % 2)]

                    def check(question: int) -> float:
                        choice, _ = student.predict(student.state(panel), question)
                        return float((choice == labels(panel, question)).mean())

                    vals = []
                    for i, q in enumerate(qs):
                        for moves in batches[i][:old//16]:
                            state = student.state(moves)
                            actions, _ = student.predict(state, q)
                            y = np.where(drill.act(moves, actions, q), actions, -actions)
                            student.feedback(state, q, y)
                        student.retain(state, q, y, reuse=i < 2)
                        vals.append(check(q))
                    cv.append(vals + [check(q) for q in qs[:3]])
            print(width, old, np.round(np.mean(cv, axis=0), 3), flush=True)


if __name__ == '__main__':
    main()
