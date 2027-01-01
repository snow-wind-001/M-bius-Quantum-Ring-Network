"""Sample first-student processor-owned objects during identical replay, outside timings."""
from hashlib import sha256
import json
from unittest.mock import patch

from experiments.shoal_scale_lease import reachable
from experiments.sounder_scale import OUT, curriculum, run
from mqr.studies.sounder_scale import Controller


def sample(arm: str, digest: str) -> dict:
    observed = []
    act = Controller.act
    def measured(s, menus):
        proposal = act(s,menus)
        if s.step==1:
            observed.append(reachable(s))
        return proposal
    with patch.object(Controller,"act",measured):
        replay = run(26501,arm,curriculum(26501))
    assert replay["history"]==digest and len(observed)==315
    return dict(peak=max(observed),last=observed[-1])


if __name__=="__main__":
    rows = json.loads(OUT.read_text())["rows"]["26501"]
    results = {m:sample(m,rows[m]["history"]) for m in ("review","fixed","lookup")}
    print(results)
    results["source"] = sha256(OUT.read_bytes()).hexdigest()
    OUT.with_name("sounder_scale_memory.json").write_text(json.dumps(results,indent=2)+"\n")
