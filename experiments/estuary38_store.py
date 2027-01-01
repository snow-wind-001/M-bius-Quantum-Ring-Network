"""Local E38 Go classroom. Submit decisions before submitting paid 16-point rank cards."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np

from experiments import berth_text
from mqr.go import GoBoard
from mqr.studies.berth_student import SnapshotRing, design
from mqr.studies.estuary38_store import (
    CARDS, MIN_SAVING, MODES, Dormant, StoredField, check, commit, dumps, loads, read,
)
from mqr.studies.harbor_engine import proposal
from mqr.studies.keel_agent import Delay

ROOT = Path(__file__).resolve().parents[1]
PRICE_FILE = ROOT/'analysis/results/cove_engine_query_dev.json'
PRICE = json.loads(PRICE_FILE.read_bytes())['price']
MUTATIONS = ('start','ask','grade','decline','seal')
OPERATIONS = ('init','status','recall', *MUTATIONS)
TIME,SPACE = (tuple(t for group in axis for t in group) for axis in berth_text.CUES)


def contract() -> str:
    """Bind the local field, cached routes, price and feature extractor to this classroom."""
    files = [Path(__file__),PRICE_FILE,berth_text.FILE,Path(berth_text.__file__),ROOT/'mqr/go.py']
    files.extend(ROOT/f'mqr/studies/{m}.py' for m in (
        'berth_student','estuary38_store','arc_engine','buoyant_engine','pier_engine',
        'keel_agent','cove_student','cove_engine','harbor_engine','reef_engine'))
    return sha256(b''.join(sha256(p.read_bytes()).digest() for p in files)).hexdigest()


def observe(words: tuple, history: list[int], points: list[int] | None) -> tuple[np.ndarray, list[int]]:
    """Construct [16,106] features solely from legal public actions and frozen language output."""
    check(type(history) is list and 16 <= len(history) <= 400 and len(history)%4==0
          and all(type(p) is int and 0<=p<100 for p in history),
          'Supply 16 to 400 stone placements in multiples of four, without passes')
    board, delay, ring = GoBoard(10), Delay(8), SnapshotRing()
    for index,p in enumerate(history,1):
        board.play(p)
        delay.push(p)
        if index>=8 and index%4==0:
            ring.push(board,delay)
    if points is None:
        points = [p for p in range(100) if board.is_legal(p)][:16]
    check(type(points) is list and len(points)==16 and
          all(type(p) is int and 0<=p<100 and board.is_legal(p) for p in points)
          and len(set(points))==16, 'Need sixteen distinct legal points')
    lang = berth_text.load()
    lag,space = map(lang.__getitem__,words)
    return design(*ring.read(lag),points,space),points


def status(model: StoredField, state: dict) -> dict:
    a = model.archive
    return dict(revision=state['revision'], policy=model.mode, current=model.current,
                paid_current=len(model.cards) if model.current else 0, updates=model.updates,
                pending=state['pending'], keys=list(a.keys), minimum_saving=a.minimum,
                closed_blocks=sum(isinstance(p,Dormant) for p in a.blocks),
                dense_blocks=sum(not isinstance(p,Dormant) for p in a.blocks),
                normals=sum(k for _,_,k in a.keys.values()), persistent_bytes=model.measure())


def _issue(model: StoredField, note: dict, **args) -> dict:
    check(model.current is not None,'Start a lesson first')
    x,points = observe(model.current,args['history'],args.get('points'))
    choice,margin = proposal(x,model.w,points)
    allowed = not args.get('observe_only',False) and len(model.cards)<CARDS
    gain = model.value(x) if allowed else None
    buy = allowed and gain>=PRICE
    result = dict(pair=points[:2], points=points, action=points[choice], margin=margin,
                  gain=gain, price=PRICE, request=buy)
    if buy:
        # The resumable pending record contains no answer. The next mutation
        # must refer to both this revision and this particular decision.
        token = [note['classroom'],note['revision'],args['history'],points]
        ticket = sha256(json.dumps(token,separators=(',',':')).encode()).hexdigest()[:24]
        note['pending'] = dict(ticket=ticket, history=args['history'], points=points,
                               action=result['action'])
        result['ticket'] = ticket
    return result


def _mutate(model: StoredField, note: dict, op: str, opts: dict) -> dict:
    pending = note['pending']
    if op in ('grade','decline'):
        check(pending is not None and opts.get('ticket') == pending['ticket'],
              'Unknown, expired or already settled ticket')
        out = dict(updated=False)
        if op == 'grade':
            x,points = observe(model.current,pending['history'],pending['points'])
            act,_ = proposal(x,model.w,points)
            check(points[act]==pending['action'],'Decision changed before payment')
            ranks = opts['ranks']
            check(type(ranks) is list,'Invalid rank sequence')
            size,steps,residual,cuts = model.learn(x,ranks)
            out = dict(updated=True, size=size, steps=steps, residual=residual, cuts=cuts,
                       max_drift=model.drift)
        note['pending'] = None
        return out
    check(pending is None,'Grade or decline the pending ticket first')
    if op == 'start':
        key = (opts['time'],opts['space'])
        check(key[0] in TIME and key[1] in SPACE,'Choose one listed time and space phrase')
        model.begin(key)
        return dict(current=key, observed_route=list(map(berth_text.load().__getitem__,key)))
    if op == 'ask':
        return _issue(model,note,**opts)
    check(op=='seal' and model.current is not None,'No open lesson')
    count = model.seal()
    return dict(protected=count, retirement=model.archive.last)


def transact(path: Path, op: str, *, at: int | None = None, **opts) -> dict:
    """Run one durable command. All mutations after initialization require the expected revision."""
    check(op in OPERATIONS,'Unknown command')
    if op == 'init':
        model = StoredField(opts.get('mode','keep'),minimum=opts.get('minimum',MIN_SAVING))
        note = dict(contract=contract(), revision=0, pending=None, classroom=uuid4().hex)
        commit(path,dumps(model,note))
        return status(model,note)
    data = read(path)
    model,note = loads(data)
    check(note.get('contract')==contract(),'Classroom code, representation or price differs')
    if op == 'status':
        return status(model,note)
    if op == 'recall':
        key = (opts['time'],opts['space'])
        check(key in model.archive.keys,'Unknown old lesson')
        x,points = observe(key,opts['history'],opts.get('points'))
        selected,margin = proposal(x,model.recall(key),points)
        idx = model.archive.keys[key][0]
        return dict(revision=note['revision'], points=points, action=points[selected], margin=margin,
                    from_archive=isinstance(model.archive.blocks[idx],Dormant))
    check(type(at) is int and at==note['revision'],'Stale revision. Run status first')
    result = _mutate(model,note,op,opts)
    note['revision'] += 1
    commit(path,dumps(model,note),data[:32])
    return dict(**result,revision=note['revision'])


def _numbers(s: str) -> list[int]:
    return [int(v) for v in s.split(',')]


def stream(path: Path) -> int:
    """Run local JSON lines from stdin, persisting every mutation before acknowledgement."""
    failures = 0
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            command = json.loads(line)
            check(type(command) is dict and 'op' in command,'Expected one command object')
            result = transact(path,**command)
        except (OSError, ValueError, TypeError, ArithmeticError, RuntimeError, KeyError,
                AssertionError, np.linalg.LinAlgError) as exc:
            result = dict(error=str(exc), advice='先用 status 检查已落盘版本')
            failures += 1
        print(json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)
    return 2 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description='10×10 公开特征课堂，落点按行编号 0 至 99')
    parser.add_argument('--file', type=Path, help='本地状态文件，父目录须已存在')
    commands = parser.add_subparsers(dest='op',required=True)
    commands.add_parser('phrases',help='查看可用时间和空间短语')
    commands.add_parser('stream',help='标准输入逐行给 JSON 命令，每步单独提交，EOF 结束')
    for name in OPERATIONS:
        p = commands.add_parser(name)
        if name == 'init':
            p.add_argument('--mode', choices=MODES, default='keep')
            p.add_argument('--minimum', type=int, default=MIN_SAVING)
        if name in MUTATIONS:
            p.add_argument('--at', type=int, required=True, help='上一命令或 status 给出的 revision')
        if name in ('start','recall'):
            p.add_argument('time')
            p.add_argument('space')
        if name in ('ask','recall'):
            p.add_argument('--history',type=_numbers,required=True,help='按顺序输入棋史，英文逗号分隔')
            p.add_argument('--points',type=_numbers,help='16 个合法落点，默认取编号最小的 16 个')
        if name=='ask':
            p.add_argument('--observe-only', action='store_true',help='只判断，不求教')
        if name in ('grade','decline'):
            p.add_argument('--ticket',required=True)
        if name=='grade':
            p.add_argument('--ranks',type=_numbers,required=True,
                           help='16 个紧凑秩，0 为最低，允许并列，无跳号，英文逗号分隔')
    args = vars(parser.parse_args())
    op, path = args.pop('op'),args.pop('file')
    try:
        if op == 'phrases':
            answer = dict(time=TIME,space=SPACE)
        else:
            check(path is not None,'Use --file PATH before the command')
            if op == 'stream':
                return stream(path)
            answer = transact(path,op,**args)
    except (OSError, ValueError, TypeError, ArithmeticError, RuntimeError, KeyError,
            AssertionError, np.linalg.LinAlgError) as exc:
        print(f'未完成命令，先用 status 检查本地状态。{exc}',file=sys.stderr)
        return 2
    print(json.dumps(answer,ensure_ascii=False,allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
