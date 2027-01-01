"""E46 public script. Nine lessons, one real restart, three audits and an empty game."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from experiments import strait46_coach as live
from experiments.estuary38_coach import ROOT, check, env, packed, read_file
from experiments.soundings45_coach import bill, local_encoder, parse


OUT = ROOT/'analysis/results/strait46_coach.json'
SEED = 46071
# Only the referee knows (time, scope, side). Qwen sees one public clause.
FIRST = ('只比较标着数字的交叉点，不计旁边的格子',
         '紧贴候选格的左邻、右邻、上邻、下邻各算一份，再求平均',
         '请用左上、左下、右上、右下紧邻交叉点的平均值')
OTHER = ('不要把周围的归属加进来，就用候选格本身',
         '求与候选格同一行或同一列且紧挨着它的邻格的均值',
         '只对四个角方向相邻的交叉点求均值，越出棋盘的不计')
NAMES = ('晨风', '潮汐', '山影')
STUDY = (
    ('晨风', FIRST[0], (0, 0, 1)), ('潮汐', FIRST[1], (1, 1, -1)), ('山影', FIRST[2], (2, 2, 1)),
    ('晨风', OTHER[2], (1, 2, -1)), ('潮汐', OTHER[0], (2, 0, 1)), ('山影', OTHER[1], (0, 1, -1)),
    ('晨风', OTHER[2], (0, 2, 1)), ('潮汐', OTHER[0], (1, 0, -1)), ('山影', OTHER[1], (2, 1, 1)),
)
REVISITS = (1, 4, 7)


def metadata() -> dict:
    """Fix public script and private scoring keys separately from the learner's journal."""
    paths = (Path(__file__), ROOT/'experiments/crossing42_run.py',
             ROOT/'experiments/estuary38_board.py', ROOT/'experiments/inlet40_change.py')
    check(len({r[:2] for _, _, r in STUDY}) == 9, 'need all time/region pairs')
    check(all(tuple(row[0] for row in STUDY[j:j+3]) == NAMES for j in (0, 3, 6)), 'order')
    return dict(seed=SEED, study=[[label, text, list(rule)] for label, text, rule in STUDY],
                revisits=list(REVISITS), human=False,
                sources={p.name: sha256(p.read_bytes()).hexdigest() for p in paths})


def quiet(_: str) -> None:
    pass


def committed(room: live.Room) -> dict:
    """Inspect the durable commitment, without consulting the label."""
    saved = json.loads(read_file(room.path))
    data = saved['data']
    check(saved['sha256'] == sha256(packed(data)).hexdigest(), 'journal checksum')
    event = data['events'][-1]
    row = event['rows'][-1]
    decision = row['decision']
    check(row['bit'] is None and row['step'] is None and row['after'] is None, 'already answered')
    check(decision['before'] == live.model_id(room.student), 'stale question')
    check(decision['buy'] != bool(event['review']), 'free action queried')
    check(decision['played'] == decision['pair'][decision['action']], 'not yet committed')
    return decision


def referee():
    return env.SayuriGTPClient(*env.discover_sayuri_paths(), board_size=10, threads=1, playouts=1)


def answer(engine, j: int, decision: dict) -> str:
    """Only the examiner receives the unobserved task."""
    from experiments.crossing42_run import judge
    return str(1 + judge(engine, decision['prefix'], STUDY[j][2], decision['pair']))


def teach(room: live.Room, j: int, scores: dict, respond) -> bool:
    """Send only a nickname and one clause with its frozen logits to the student."""
    nickname, text, _ = STUDY[j]
    return room.start(nickname, text, scores[text], respond, quiet)


def before(path: Path, scores: dict, reply) -> bytes:
    """Interrupt the first changed lesson after exactly one paid answer."""
    room = live.Room(path, new=True, seed=SEED)
    check(room.resume(), 'new lesson')
    for j in range(3):
        check(teach(room, j, scores, lambda _: reply(j, committed(room))), 'prior lesson')

    def pause(_):
        d = committed(room)
        if d['turn'] == 1:
            return 'q'
        check(d['turn'] == 0, 'first prompt')
        return reply(3, d)

    check(not teach(room, 3, scores, pause), 'did not pause')
    check(len(room.student.cards) == 1 and len(room.events[3]['rows']) == 2, 'pause boundary')
    return read_file(path)


def child(path: Path, device: str) -> None:
    """Run Qwen once per distinct public clause, then teach in a short-lived process."""
    encoder = local_encoder(device)
    scores = {text: parse(encoder, text) for text in FIRST + OTHER}
    payload = dict(scores=scores, tokens=encoder.tokens)
    del encoder
    path.with_suffix('.logits').write_bytes(packed(payload))
    with referee() as engine:
        before(path, scores, lambda j, d: answer(engine, j, d))


def after(path: Path, scores: dict, reply) -> live.Room:
    """Check the pending choice, resume the lesson, and test both recall and rollback."""
    raw = read_file(path)
    peek = live.Room(path)
    check(not peek.resume(readonly=True) and read_file(path) == raw, 'read-only recovery')
    pending = committed(peek)
    room = live.Room(path)
    resumed = False

    def accept(_):
        nonlocal resumed
        d = committed(room)
        if not resumed:
            check(d == pending, 'changed pending question')
            resumed = True
        return reply(3, d)

    check(room.resume(accept, quiet) and resumed, 'resume')
    for j in range(4, len(STUDY)):
        check(teach(room, j, scores, lambda _: reply(j, committed(room))), 'remaining lesson')
        check(len(room.student.blocks) == 1+j//6, 'expansion')
    stamp = live.model_id(room.student)
    for course in REVISITS:
        check(room.review(course, lambda _: reply(course-1, committed(room)), quiet), 'review')
        check(stamp == live.model_id(room.student), 'review altered model')
    check(room.start('跳过', FIRST[0], scores[FIRST[0]], lambda _: 's', quiet), 'empty lesson')
    check(stamp == live.model_id(room.student), 'empty lesson altered model')
    return room


def capture(path: Path, device: str) -> dict:
    """Use two actual processes. No private classroom file is accepted as an input."""
    script = metadata()
    inputs = env.lock()
    launch = ('from analysis.strait46_coach_check import child; '
              'import sys; from pathlib import Path; child(Path(sys.argv[1]),sys.argv[2])')
    subprocess.run([sys.executable, '-B', '-c', launch, str(path), device], cwd=ROOT, check=True)
    pause_sha = sha256(read_file(path)).hexdigest()
    lang = json.loads(path.with_suffix('.logits').read_bytes())
    with referee() as engine:
        room = after(path, lang['scores'], lambda j, d: answer(engine, j, d))
    check(script == metadata() and inputs == env.lock(), 'inputs changed')
    return dict(script=script, device=device, pause_sha=pause_sha, language=lang,
                teacher=inputs, journal=room.data)


def decisions(p: list[float]) -> list[int]:
    """Unique time, region, side and joint MAP. Mark ties explicitly."""
    a = np.asarray(p).reshape(2, 3, 3)
    def guess(v):
        top = np.flatnonzero(v >= v.max()-1.e-10)
        return int(top[0]) if len(top) == 1 else -1
    return [guess(v) for v in (a.sum((0, 2)), a.sum((0, 1)), a.sum((1, 2)), a.ravel())]


def verify(path: Path, record: dict) -> dict:
    """Replay at the original interruption point using only stored scores and answers."""
    check(record['script'] == metadata(), 'different script')
    data = record['journal']
    events = data['events']
    check([e['review'] for e in events] == [0]*len(STUDY)+list(REVISITS)+[0], 'wrong lessons')
    lang = record['language']
    check(set(lang['scores']) == set(FIRST+OTHER) and lang['tokens'] > 0, 'language records')
    paid = iter((event['review']-1 if event['review'] else k, row)
                for k, event in enumerate(events) for row in event['rows'] if row['bit'] in (0, 1))

    def replay(j, d):
        idx, row = next(paid)
        check(idx == j and packed(row['decision']) == packed(d), 'wrong receipt')
        return str(1+row['bit'])

    raw = before(path, lang['scores'], replay)
    check(sha256(raw).hexdigest() == record['pause_sha'], 'different paused journal')
    room = after(path, lang['scores'], replay)
    check(next(paid, None) is None and packed(room.data) == packed(data), 'different final record')
    clean = read_file(path)
    fresh = live.Room(path)
    check(fresh.resume(readonly=True) and fresh.report() == room.report(), 'read-only replay')
    check(clean == read_file(path) and path.stat().st_mode & 0o777 == 0o600, 'private storage')
    check(all(text.encode() not in clean for text in FIRST+OTHER), 'raw clause retained')
    ledger = [bill(e) for e in events]
    check(all(e['end']['history'][-2:] == [100, 100] for e in events), 'double pass')
    check(all(2 <= b['updates'] == b['replies'] <= 4 and not b['skipped']
              for b in ledger[:9]), 'teaching budget')
    check(all(b['replies'] == 8 and not b['updates'] for b in ledger[9:12]), 'review budget')
    check(ledger[-1]['skipped'] == 8 and not ledger[-1]['replies'], 'skip')
    stats = []
    calls = 0
    for j, (_, text, (t, s, z)) in enumerate(STUDY):
        side = int(z < 0)
        truth = [t, s, side, side*9+3*t+s]
        event = events[j]
        observed = decisions(event['end']['post'])
        replies = ledger[j]['replies']
        calls += (1+int(t != 0))*(replies + 8*int(j+1 in REVISITS))
        stats.append(dict(qwen=int(np.argmax(lang['scores'][text])), correct=truth,
                          guess=observed, route=event['closure']['route']))
    count = np.sum([np.equal(row['guess'], row['correct']) for row in stats], axis=0).tolist()
    return dict(lessons=stats, matched=count, ledger=ledger, teacher_calls=calls,
                games=room.games, sealed=len(room.lessons), memory=room.student.memory(),
                max_drift=max(e['end']['drift'] for e in events), resumed=True,
                review_unchanged=True, skipped_rolled_back=True)


def main() -> None:
    cli = argparse.ArgumentParser(description='Collect or verify fixed synthetic teaching receipts')
    cli.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    cli.add_argument('--replay', action='store_true', help='require prior results')
    args = cli.parse_args()
    with TemporaryDirectory(prefix='strait46-check-') as root:
        if OUT.exists() or args.replay:
            record = json.loads(OUT.read_bytes())
            check(record['summary'] == verify(Path(root)/'verify.json', record), 'changed replay')
        else:
            record = capture(Path(root)/'game.json', args.device)
            record['summary'] = verify(Path(root)/'verify.json', record)
            with OUT.open('x') as f:
                json.dump(record, f, indent=1, allow_nan=False, ensure_ascii=False)
        print(record['summary'])


if __name__ == '__main__':
    main()
