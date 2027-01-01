"""Rehearsal only. Fixed public script, actual frozen Qwen, post-move Sayuri replies."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from experiments import soundings45_coach as live


OUT = live.ROOT/'analysis/results/soundings45_coach.json'
CLAUSE = '看与落点横竖相接的几个点的均值'
LABEL = '晨风'
SEED = 45071
RULE = (1,1,-1)  # current minus four moves ago, axial neighbors, white


def metadata() -> dict:
    """Called independently of the learner, before any teaching occurs."""
    names = (Path(__file__),live.ROOT/'experiments/crossing42_run.py',
             live.ROOT/'experiments/estuary38_board.py',live.ROOT/'experiments/inlet40_change.py')
    return dict(script='public dry run only, no human answers',rule=list(RULE),
                clause=CLAUSE,label=LABEL,seed=SEED,
                sources={p.name:sha256(p.read_bytes()).hexdigest() for p in names})


def quiet(_: str) -> None:
    pass


def pending(room: live.Room) -> dict:
    """Read the committed action from disk, before asking or accepting an engine bit."""
    event = json.loads(live.read_file(room.path))['data']['events'][-1]
    row = event['rows'][-1]
    decision = row['decision']
    live.check(row['bit'] is None and row['step'] is None, 'unexpected existing answer')
    live.check(decision['before']==live.model_id(room.student), 'stale commitment')
    live.check(decision['buy'] != bool(event['review']), 'free action queried')
    live.check(decision['played']==decision['pair'][decision['action']], 'wrong move')
    return decision


def teacher(room: live.Room, engine) -> str:
    """Only use the current pre-move prefix and the pair committed by the learner."""
    from experiments.crossing42_run import judge

    d = pending(room)
    return str(1+judge(engine,d['prefix'],RULE,d['pair']))


def referee():
    return live.env.SayuriGTPClient(*live.env.discover_sayuri_paths(),
                                    board_size=10,threads=1,playouts=1)


def first(path: Path, device: str) -> None:
    """Child process owns Qwen. Close it after a single response and one pending choice."""
    encoder = live.local_encoder(device)
    scores = live.parse(encoder,CLAUSE)
    del encoder
    room = live.Room(path,new=True,seed=SEED)
    live.check(room.resume(),'first visit')
    with referee() as engine:
        def pause(_):
            if room.student.cards:
                pending(room)
                return 'q'
            return teacher(room,engine)
        live.check(not room.start(LABEL,CLAUSE,scores,pause,quiet),'did not pause')
    live.check(len(room.student.cards)==1 and len(room.events[0]['rows'])==2,'wrong prefix')


def finish(path: Path) -> dict:
    """Resume the child journal in the parent, review once, and roll back one empty lesson."""
    raw = live.read_file(path)
    paused = live.Room(path)
    live.check(not paused.resume(readonly=True) and live.read_file(path)==raw, 'pending replay')
    second = pending(paused)
    room = live.Room(path)
    with referee() as engine:
        def answer(_):
            if not room.games and len(room.student.cards)==1:
                live.check(pending(room)==second,'different second question')
            return teacher(room,engine)
        live.check(room.resume(answer,quiet),'resume')
        before = live.model_id(room.student)
        live.check(room.review(1,answer,quiet) and before==live.model_id(room.student),'review')
    live.check(room.start('跳过',CLAUSE,room.lessons[0]['scores'],lambda _:'s',quiet)
               and before==live.model_id(room.student),'skipped lesson')
    return dict(pause_sha=sha256(raw).hexdigest(),journal=room.data)


def verify(path: Path, record: dict) -> dict:
    """Recreate the exact interrupted journal, then replay every choice without a teacher."""
    live.check(record['script']==metadata(),'changed script')
    data = record['journal']
    lesson,review,skipped = data['events']
    assert lesson['label']==LABEL and lesson['word']==sha256(CLAUSE.encode()).hexdigest()
    assert data['seed']==SEED and [e['review'] for e in data['events']]==[0,1,0]
    replay = live.Room(path,new=True,seed=SEED)
    live.check(replay.resume(),'new replay')
    first_answer = lesson['rows'][0]['bit']
    live.check(first_answer in (0,1),'missing first answer')
    replies = iter([str(1+first_answer),'q'])
    live.check(not replay.start(LABEL,CLAUSE,lesson['scores'],lambda _:next(replies),quiet)
               and sha256(live.read_file(path)).hexdigest()==record['pause_sha'],'pause integrity')
    room = live.Room(path)
    bills = [live.bill(e) for e in data['events']]
    assert 1<=bills[0]['updates']==bills[0]['replies']<=4 and not bills[0]['skipped']
    assert bills[1]['replies']==8 and not bills[1]['updates']
    assert bills[2]['skipped']==8 and not bills[2]['updates'] and not bills[2]['replies']
    sequence = iter(str(1+r['bit']) for event in (lesson,review) for r in event['rows']
                    if r['bit'] in (0,1))
    next(sequence)  # Already consumed before the outstanding second action.
    live.check(room.resume(lambda _:next(sequence),quiet),'teaching replay')
    before = live.model_id(room.student)
    live.check(room.review(1,lambda _:next(sequence),quiet) and next(sequence,None) is None,
               'review replay')
    live.check(room.start('跳过',CLAUSE,lesson['scores'],lambda _:'s',quiet),'rollback replay')
    live.check(before==live.model_id(room.student) and room.data==data,'different classroom')
    raw = live.read_file(path)
    other = live.Room(path)
    live.check(other.resume(readonly=True) and other.report()==room.report()
               and live.read_file(path)==raw and CLAUSE.encode() not in raw,'read-only replay')
    assert room.games==3 and len(room.lessons)==1 and path.stat().st_mode&0o777==0o600
    assert all(e['end']['history'][-2:]==[100,100] for e in (lesson,review,skipped))
    return dict(ledger=bills,teacher_calls=(1+int(RULE[0]!=0))*sum(b['replies'] for b in bills),
                games=room.games,sealed=len(room.lessons),memory=room.student.memory(),
                max_drift=max(e['end']['drift'] for e in data['events']),
                resumed=True,review_unchanged=True,skipped_rolled_back=True)


def main() -> None:
    cli = argparse.ArgumentParser(description='Run once with local models, or verify saved receipts')
    cli.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    cli.add_argument('--replay',action='store_true',help='require prior results, no Qwen or teacher')
    args = cli.parse_args()
    with TemporaryDirectory(prefix='soundings45-check-') as root:
        if OUT.exists() or args.replay:
            record = json.loads(OUT.read_bytes())
            live.check(record['summary']==verify(Path(root)/'verify.json',record),'different replay')
        else:
            script = metadata()
            teacher_inputs = live.env.lock()
            path = Path(root)/'scripted.json'
            code = ('import sys; from pathlib import Path; '
                    'from analysis.soundings45_coach_check import first; '
                    'first(Path(sys.argv[1]),sys.argv[2])')
            subprocess.run([sys.executable,'-B','-c',code,str(path),args.device],
                           cwd=live.ROOT,check=True)
            record = dict(script=script,device=args.device,teacher=teacher_inputs,**finish(path))
            live.check(metadata()==script and teacher_inputs==live.env.lock(),'changed inputs')
            record['summary'] = verify(Path(root)/'verify.json',record)
            with OUT.open('x') as f:
                json.dump(record,f,indent=1,allow_nan=False,ensure_ascii=False)
        print(record['summary'])


if __name__ == '__main__':
    main()
