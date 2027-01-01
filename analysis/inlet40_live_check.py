"""Exercise real local Qwen, two persisted lessons and an audit using scripted feedback."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.inlet40_live import Room, words, coach

OUT = Path(__file__).resolve().parent/'results/inlet40_live.json'


def trial(encoder,path: Path) -> dict:
    def scripted(_):
        return '1' if len(room.event['rows'])%2==0 else '2'

    room = Room(path,new=True,checks=4)
    assert room.resume()
    queries,targets = [],[]
    for i,lines in enumerate([['看当前棋局，取十字相邻的平均。','区域照旧，退到八手以前。'],
                              ['改看四手前的棋面。','按斜对角相邻位置的均值来比较。']]):
        session = words.Session(encoder,room.reader)
        group = [list(session.say(t)) for t in lines]
        target = ((2,1),(1,2))[i]
        if i==0:
            assert not room.start(session.current,target,lambda _: 'q',lambda _:None)
            assert room.reader.count==room.base_paid
        else:
            assert room.start(session.current,target,scripted,lambda _:None)
        queries.append(group)
        targets.append(list(target))
        del session,room
        room = Room(path)
        assert room.resume(scripted,lambda _:None)
        assert room.courses[i]['query']==group[-1] and room.reader.count==room.base_paid+2*(i+1)
        assert path.stat().st_mode & 0o777 == 0o600
        assert not any(line in path.read_text() for line in lines)
    before = coach.model_digest((*room.actors,room.reader))
    assert room.review(1,scripted,lambda _:None)
    assert before==coach.model_digest((*room.actors,room.reader))
    restored = Room(path)
    assert restored.resume() and before==coach.model_digest((*restored.actors,restored.reader))
    return dict(kind='scripted feedback only',queries=queries,targets=targets,mode=restored.policy,
                old_language=restored.base_paid,new_language=restored.reader.count-restored.base_paid,
                old_anchors=len(restored.reader.anchors),actions=[r['end']['played'] for r in
                restored.courses if r['kind']=='new'],costs=coach.summary(restored.data)['costs'],
                contract=restored.digest,model_digest=before,weights=words.WEIGHTS)


if __name__=='__main__':
    with TemporaryDirectory() as temp:
        results = trial(words.local_encoder('cuda'),Path(temp)/'private.json')
    print(results)
    if OUT.exists():
        assert results==json.loads(OUT.read_bytes())
    else:
        with OUT.open('x') as f:
            json.dump(results,f,indent=1,allow_nan=False)
