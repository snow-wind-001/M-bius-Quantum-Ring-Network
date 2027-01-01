"""Re-execute every E16 main game. Separately verify the on-disk interactive path."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.keel_live import Archive
from experiments.keel_play import (DEST, DOMAINS, MODES, ROOT, SEEDS, closest, language, run)


def service() -> dict:
    lib = language()
    table = list(lib)
    first,second = '尽量靠近我标的位置。','尽量远离我标的位置。'
    assert first in table and second in table
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'stream.e16'
        a = Archive(path,16673,lib.__getitem__)
        restarts = 0
        games = []
        for g in range(4):
            if g:
                a.handle(dict(op='next',version=a.version))
            hits,fees,delays = [],[],[]
            start = a.view()['paid']
            for n in range(32):
                # Exact same UI protocol. The server never receives lag or target.
                text = (first,second)[n%2]
                state = a.handle(dict(op='play',text=text,signal='竹影',version=a.version))
                lag = 2
                last = state['last']
                direction = int(text==second)^int(g==2)
                target = closest(last['history'],last['pair'],lag)^direction
                verdict = last['move']==last['pair'][target]
                hits.append(int(verdict))
                fees.append(int(state['pending']))
                if state['pending']:
                    if len(delays)<2:
                        a = Archive(path,16673,lib.__getitem__)
                        restarts += 1
                        assert a.view()==state
                    result = a.handle(dict(op='mark',correct=verdict,version=a.version))
                    if not verdict:
                        delays.append(n)
            state = a.view()
            assert sum(fees)==state['paid']-start and state['history'][-2:]==[100,100]
            a = Archive(path,16673,lib.__getitem__)
            assert a.view()==state
            restarts += 1
            games.append(dict(hit=sum(hits),paid=sum(fees),changes=delays,
                              signals=state['signals'],margin=state['score'],width=state['capacity']))
        return dict(restarts=restarts,bytes=path.stat().st_size,games=games)


def main() -> None:
    saved = json.loads(DEST.read_bytes())['results']
    cases,paid = 0,0
    jobs = [(s,d,MODES,saved[d][str(s)]['spaced']['ledger']) for s in SEEDS for d in DOMAINS]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for s,d,arms in pool.map(run,jobs):
            expected = saved[d][str(s)]
            for k,row in arms.items():
                ref = expected[k]
                for data in (ref,row):
                    data.pop('ms')
                if row!=ref:
                    raise RuntimeError((s,d,k,[i for i in ref if ref[i]!=row[i]]))
                cases += 1
                paid += row['ledger']
    out = dict(original=sha256(DEST.read_bytes()).hexdigest(),streams=cases,games=cases*16,
               actions=cases*512,paid=paid,interaction=service())
    print(out)
    (ROOT/'analysis/results/keel_replay.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    main()
