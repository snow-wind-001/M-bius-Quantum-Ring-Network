"""E39 local teaching with paired students and independent, prediction-blind exams."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

import numpy as np

from experiments import estuary38_coach as previous
from experiments.estuary38_coach import (
    ROOT, SPACE, TIME, check, coord, diagram, env, key_of, packed, phrases, read_file,
)
from mqr.go import GoBoard
from mqr.studies.keel_agent import Delay
from mqr.studies.sound39_student import Pupil, SnapshotRing, menu_data

STAGES = {'before':'课前盲评', 'after':'结课盲评', 'old':'旧课盲评', 'teach':'课堂教学'}


def contract() -> str:
    paths = (Path(__file__), ROOT/'mqr/studies/sound39_student.py',
             ROOT/'mqr/studies/estuary38_general.py',ROOT/'mqr/studies/sound39_risk.py')
    return sha256(previous.contract().encode() + b''.join(p.read_bytes() for p in paths)).hexdigest()


def model_digest(*actors) -> str:
    """Hash live numerical state, including both memories, to detect mutation on blind trials."""
    h = sha256()

    def visit(v):
        h.update(type(v).__name__.encode())
        if isinstance(v,np.ndarray):
            h.update(str((v.shape,v.dtype)).encode())
            h.update(v.tobytes())
        elif isinstance(v,(list,tuple)):
            for x in v:
                visit(x)
        elif isinstance(v,dict):
            for k,x in v.items():
                visit(k)
                visit(x)
        elif hasattr(v,'__dict__'):
            visit(vars(v))
        else:
            h.update(repr(v).encode())
        h.update(b'\x00')

    visit(actors)
    return h.hexdigest()


def position(stones) -> bytes:
    return bytes(int(a)+1 for a in stones)


def scene(board: GoBoard, ring: SnapshotRing, words: tuple, query: tuple, points: list) -> dict:
    """Separate the coach's literal cue from either student's cached language route."""
    intended = TIME.index(words[0])//4
    past,_ = ring.read(intended)
    return dict(words=words, lag=intended, history=board.move_history.copy(),
                current=board.board.copy(), past=list(past.board), points=points,
                x=menu_data(ring,query,points))


def independent(seed: int, lesson: int, stage: str, occasion: int, number: int,
                words: tuple, query: tuple, seen: set) -> dict:
    """Generate a public board and a uniformly ordered pair without any student input."""
    for attempt in range(100):
        rnd = random.Random(f'exam39/{seed}/{lesson}/{stage}/{occasion}/{number}/{attempt}')
        board, delay, ring = GoBoard(10), Delay(8), SnapshotRing()
        for i in range(rnd.choice(env.TIMES)):
            p = env.menu(board,rnd,1)[0]
            board.play(p)
            delay.push(p)
            if i>=7 and (i+1)%4==0:
                ring.push(board,delay)
        if position(board.board) in seen:
            continue
        menu = env.menu(board,rnd,16)
        seen.add(position(board.board))
        return scene(board,ring,words,query,menu)
    raise ValueError('无法产生独立棋面')


def training(actor: Pupil, seed: int, course: int, words: tuple, query: tuple, histories: list):
    """Two games. Only bank selects the pair and purchases. Commit before yielding."""
    # Match the public E39 training sequence. Reserve its review RNG draws
    # without asking the teacher for a second label on a training position.
    plan = random.Random(f'court38/{seed}')
    for i in range(course):
        plan.sample(range(3),2)
        if i%3==2:
            plan.randrange(3)
    styles = plan.sample(range(3),2)
    for offset,style in enumerate(styles):
        n = 2*course+course//3+offset
        board,delay = env.beginning(17000000+seed,n,None)
        ring,seen = SnapshotRing(),np.zeros(100,int)
        rng = random.Random(612000000+100*seed+n)
        while not board.game_over:
            t = len(board.move_history)
            if t<=48 and t%4==0:
                ring.push(board,delay)
            if t in env.TIMES:
                points = env.menu(board,random.Random(655000000+1000*seed+n*10+env.TIMES.index(t)),16)
                data = scene(board,ring,words,query,points)
                ij,action,buy,gain = actor.choose(data['x'],points)
                order = [int(i) for i in ij] + [i for i in range(16) if i not in ij]
                data['points'] = [points[i] for i in order]
                data['x'] = data['x'][order]
                move = data['points'][action]
                board.play(move)
                delay.push(move)
                data.update(action=int(action),buy=bool(buy),gain=float(gain),game=offset+1,
                            played=board.move_history[-1])
                yield data
            else:
                p = env.prism_engine.old.filler(board,style,rng,seen)
                board.play(p)
                delay.push(p)
            check(len(board.move_history)<425,'对局过长')
        check(board.move_history[-2:]==[100,100],'对局未完成')
        histories.append(board.move_history.copy())


def display(data: dict, task: int, stage: str, number: int, total: int) -> str:
    """No student action, preference, gain or reply is displayed on a blind trial."""
    pts = tuple(data['points'][:2])
    left,right = (diagram(tuple(data[k]),pts) for k in ('current','past'))
    grids = '\n'.join(a+'    '+b for a,b in zip(left,right))
    n = len(data['history'])
    history = ' '.join(map(coord,data['history']))
    if stage=='teach':
        note = f"第 {data['game']} 盘，黑棋已落 {coord(data['played'])}。点评只用于后续判断。"
    else:
        note = '两位学生的答案均已锁定。本题不教学，请独立判断。'
    return (f"\n第 {task+1} 课 · {STAGES[stage]} {number}/{total} · {' ／ '.join(data['words'])}\n"
            f"黑白交替棋谱  {history}\n"
            f"当前盘 · {n} 手                     指令指定盘 · {n-4*data['lag']} 手\n"
            f"{grids}\nX 黑  O 白  . 空  数字标注两点，指定历史盘上可能有子。\n"
            f"1 = {coord(pts[0])}    2 = {coord(pts[1])}    {note}")


def predict(actors: tuple, x: np.ndarray, key: tuple | None) -> list[int]:
    values = [int(s.select(x,key)) for s in actors]
    check(all(v in (0,1) for v in values),'预测无效')
    return values


def tally(rows: list[dict]) -> dict:
    """Count a teacher's response once even though two models are examined."""
    answered = [r for r in rows if r['bit']>=0]
    wins = [[v==r['bit'] for v in r['pred']] for r in answered]
    return dict(offered=len(rows), paid=len(answered), skipped=len(rows)-len(answered),
                hits=[sum(x[i] for x in wins) for i in range(2)],
                only=[sum(x[i] and not x[1-i] for x in wins) for i in range(2)])


def score(actors: tuple, panel: list, key: tuple | None) -> dict:
    """Re-score an already-labelled fixed panel. Never expose labels to an actor."""
    return tally([dict(bit=bit,pred=predict(actors,x,key)) for x,bit in panel])


def threshold(curve: list[dict]) -> list[dict]:
    values = []
    for k in (0,1):
        ok = [s['paid']>0 and s['hits'][k]*5>=4*s['paid'] for s in curve]
        values.append(dict(first=next((n for n,b in enumerate(ok) if b),None),
                           stable=next((n for n in range(len(ok)) if all(ok[n:])),None)))
    return values


def transfer(thresholds: list[dict]) -> dict:
    """Paired saving for a common feedback stream, conditional on an identifiable ratio."""
    out = {}
    for kind in ('first','stable'):
        bank,solo = [item[kind] for item in thresholds]
        out[kind] = (solo-bank)/solo if bank is not None and solo is not None and solo>0 else None
    return out


def billed(data: dict) -> dict:
    rows = [r for event in data['courses'] for r in event['rows']]
    return {k:tally([r for r in rows if (r['stage']=='teach')==(k=='teaching')])
            for k in ('teaching','checks')}


def ratio(row: dict) -> str:
    return ' ／ '.join(f"{h}/{row['paid']}" if row['paid'] else '无回答' for h in row['hits'])


def summary(data: dict) -> dict:
    """Summarize answered examples, retaining zero/failed courses and later locked-panel drift."""
    lessons = {}
    visits = []
    for event in data['courses']:
        info = event['end']
        if info is None:
            continue
        if event['kind']=='new':
            lessons[event['task']] = dict(course=event['task']+1,ids=event['ids'],
                scores={k:info[k] for k in ('before','teach','after','curve','n80')},
                transfer=transfer(info['n80']),worst_pp=[None,None],later=0)
        if 'revisit' in info:
            v = info['revisit']
            visits.append(dict(course=v['target']+1,after_lessons=v['age'],fresh=v['new'],
                               fixed_after=v['baseline'],fixed_now=v['now']))
            lesson = lessons[v['target']]
            if v['age']>0:
                lesson['later'] += 1
                n = v['baseline']['paid']
                if n:
                    for j in (0,1):
                        lost = v['baseline']['hits'][j]-v['now']['hits'][j]
                        lesson['worst_pp'][j] = max(lesson['worst_pp'][j] or 0.,100.*lost/n)
    eligible = [r['scores']['n80'] for r in lessons.values() if r['scores']['before']['paid']]
    rates = dict(assessed=len(eligible), no_answer=len(lessons)-len(eligible),
                 first=[sum(x[k]['first'] is not None for x in eligible) for k in (0,1)],
                 stable=[sum(x[k]['stable'] is not None for x in eligible) for k in (0,1)])
    return dict(models=['bank','solo'],costs=billed(data),lessons=list(lessons.values()),n80_counts=rates,
                visits=visits,unfinished=any(e['end'] is None for e in data['courses']))


def report(data: dict) -> str:
    fees = billed(data)
    lines = ['命中数按 继承经验 ／ 每课重学 排列，同一点评只计费一次。']
    if any(event['pending'] is not None for event in data['courses']):
        lines.append('有一题待答，暂未计入教学或盲评数。')
    for key,title in (('teaching','教学'),('checks','盲评')):
        x = fees[key]
        lines.append(f"{title}提问 {x['offered']}，有效 {x['paid']}，跳过 {x['skipped']}。")
    for event in data['courses']:
        i = event['task']+1
        info = event['end']
        if info is None:
            lines.append(f'第 {i} 课仍在进行，重新打开可继续。')
            continue
        if event['kind']=='new':
            lines.append(f"第 {i} 课  {' ／ '.join(key_of(event['ids']))}，教学 {info['teach']['paid']} 位。")
            lines.append(f"  课前新卷 {ratio(info['before'])}，结课新卷 {ratio(info['after'])}。")
            def label(n):
                return str(n) if n is not None else ('未达' if info['before']['paid'] else '无回答')
            values = ' ／ '.join(label(v['stable']) for v in info['n80'])
            lines.append(f"  课前固定卷结课 {ratio(info['curve'][-1])}，持续达 80% 所需教学位 {values}。")
            gain = transfer(info['n80'])['stable']
            if gain is not None:
                lines.append(f"  同位证据下的持续达标反馈节约比例 {gain:+.1%}。")
        if 'revisit' in info:
            v = info['revisit']
            lines.append(f"  第 {v['target']+1} 课，之后学了 {v['age']} 课。新盲卷 {ratio(v['new'])}。")
            lines.append(f"  固定结课卷 {ratio(v['baseline'])} → {ratio(v['now'])}。")
    return '\n'.join(lines)


class Pause(Exception):
    """A durable question is pending. Continue by re-opening the log."""


class Classroom(previous.Classroom):
    """E39 command log. Reuse E38 private atomic writes, never open an E38 classroom."""

    def __init__(self, path: Path, *, new: bool = False, seed: int = 39101, checks: int = 4):
        self.path = path
        self.version = None
        self.language = env.lang.load()
        self.actors = Pupil('bank'),Pupil('solo')
        self.digest = contract()
        if new:
            check(type(seed) is int and 0<=seed<10**8 and type(checks) is int and
                  1<=checks<=24,'检查题数须为 1 到 24，种子须在 0 到 99999999 之间')
            self.data = dict(format='sound39/1',contract=self.digest,seed=seed,checks=checks,courses=[])
            self.save()
        else:
            raw = read_file(path)
            wrapper = json.loads(raw)
            self.data = wrapper['data']
            check(wrapper['sha256']==sha256(packed(self.data)).hexdigest() and
                  self.data['format']=='sound39/1' and self.data['contract']==self.digest,
                  '存档损坏或代码与课堂版本不同，已停止写入')
            self.version = sha256(raw).digest()
        self.courses = self.data['courses']
        self.lessons = []
        self.seen = set()
        self.blind = set()
        self.ready = False

    def status(self) -> str:
        a,b = self.actors[0].book.constraints()
        check(np.min(a@self.actors[0].p-b,initial=0.)>=-1.e-8,'旧课保护异常')
        costs = billed(self.data)
        return (f"已封存 {len(self.lessons)} 课，保护行 {len(b)}。"
                f"教学 {costs['teaching']['paid']} 位，盲评 {costs['checks']['paid']} 位。")

    def resume(self, ask=input, show=print) -> bool:
        check(not self.ready and not self.lessons and self.actors[0].key is None,'请从文件重新打开')
        for i,event in enumerate(self.courses):
            check(event['end'] is not None or i+1==len(self.courses),'日志次序错误')
            if not self._execute(i,event,ask,show):
                return False
        self.ready = True
        return True

    def _add(self, kind: str, task: int, ids: list, ask, show) -> bool:
        check(self.ready,'先恢复尚未完成的操作')
        check(len(packed(self.data))+64000<previous.LIMIT,'本存档容量不足，仍可查阅原记录')
        entry = dict(kind=kind,task=task,ids=ids,rows=[],pending=None,end=None)
        self.courses.append(entry)
        self.save()
        self.ready = False
        self.ready = self._execute(len(self.courses)-1,entry,ask,show)
        return self.ready

    def new_course(self, ids: list, ask=input, show=print) -> bool:
        key = key_of(ids)
        check(key not in self.actors[0].book.keys,'已封存的组合请用 audit 检查')
        return self._add('new',len(self.lessons),list(ids),ask,show)

    def review(self, number: int, ask=input, show=print) -> bool:
        check(type(number) is int and 1<=number<=len(self.lessons),'无此封存课')
        return self._add('audit',number-1,self.lessons[number-1]['ids'],ask,show)

    def _receive(self, d: dict, task: int, stage: str, number: int, total: int,
                 predictions: list[int]) -> dict:
        bits = packed([task,stage,number,d['history'],d['points'],d['words'],d['x'].tolist(),
                       d.get('gain'),d.get('played'),predictions])
        token = sha256(bits).hexdigest()
        record = dict(id=token,stage=stage,task=task,pred=predictions)
        event = self.event
        if self.index < len(event['rows']):
            previous_row = event['rows'][self.index]
            bit = previous_row['bit']
            check(previous_row==dict(**record,bit=bit) and type(bit) is int and bit in (-1,0,1),
                  '已提交判词与重放不一致')
        else:
            check(event['end'] is None and event['pending'] in (None,token),'待答题不一致')
            if event['pending'] is None:
                # A blind question contains a commitment only. Plain predictions
                # are never shown or written to the pending record.
                event['pending'] = token
                self.save()
            self.show(display(d,task,stage,number,total))
            while True:
                reply = self.ask('更偏好哪一点？ 1 / 2，s 跳过，q 暂停 > ').strip().lower()
                if reply=='q':
                    raise Pause
                if reply in ('1','2','s'):
                    break
                self.show('请输入 1、2、s 或 q。')
            bit = {'1':0,'2':1,'s':-1}[reply]
            event['rows'].append(dict(**record,bit=bit))
            event['pending'] = None
            self.save()
        self.index += 1
        return dict(**record,bit=bit)

    def _exam(self, task: int, words: tuple, stage: str) -> tuple[list,dict]:
        key = None if stage=='before' else words
        query = tuple(self.language[w] for w in words)
        before = model_digest(self.actors)
        panel,rows = [],[]
        count = self.data['checks']
        for i in range(count):
            d = independent(self.data['seed'],task,stage,self.occasion,i,words,query,self.seen)
            self.blind.add(position(d['current']))
            predictions = predict(self.actors,d['x'],key)
            row = self._receive(d,task,stage,i+1,count,predictions)
            panel.append((d['x'],row['bit']))
            rows.append(row)
        check(model_digest(self.actors)==before,'检查改变了学生状态')
        return panel,tally(rows)

    def _old(self, task: int) -> dict:
        initial = self.lessons[task]
        words = key_of(initial['ids'])
        _,fresh = self._exam(task,words,'old')
        return dict(target=task,age=len(self.lessons)-1-task,new=fresh,
                    baseline=initial['after'],now=score(self.actors,initial['panel'],words))

    def _lesson(self, event: dict) -> dict:
        task = event['task']
        words = key_of(event['ids'])
        query = tuple(self.language[w] for w in words)
        check(task==len(self.lessons),'课程顺序不一致')
        for s in self.actors:
            s.begin(words)
        pre,before = self._exam(task,words,'before')
        curve = [before]
        histories,orders,actions = [],[],[]
        for step,d in enumerate(training(self.actors[0],self.data['seed'],task,words,query,histories),1):
            stone = position(d['current'])
            check(stone not in self.blind,'教学撞上已盲评棋面，停止重放')
            self.seen.add(stone)
            predictions = predict(self.actors,d['x'],None)
            check(predictions[0]==d['action'] and d['points'][d['action']]==d['played'],
                  '动作未提前提交')
            actions.append([d['points'][:2],d['played'],predictions,d['buy'],d['gain']])
            if not d['buy']:
                continue
            row = self._receive(d,task,'teach',step,16,predictions)
            orders.append(row)
            if row['bit']>=0:
                delta = d['x'][1]-d['x'][0]
                for actor in self.actors:
                    actor.update(delta.copy(),row['bit'])
                curve.append(score(self.actors,pre,None))
        check(len(actions)==16 and len(histories)==2,'教学盘数不完整')
        for s in self.actors:
            check(len(s.cards)==len(curve)-1,'训练反馈未对齐')
            s.seal()
        curve[-1] = score(self.actors,pre,words)
        panel,after = self._exam(task,words,'after')
        self.lessons.append(dict(ids=event['ids'],after=after,panel=panel))
        return dict(before=before,teach=tally(orders),after=after,curve=curve,n80=threshold(curve),
                    played=len(actions),trajectory=sha256(packed([histories,actions])).hexdigest())

    def _execute(self, i: int, event: dict, ask, show) -> bool:
        self.occasion,self.event,self.index = i,event,0
        self.ask,self.show = ask,show
        task = event['task']
        try:
            if event['kind']=='new':
                result = self._lesson(event)
                if task>0:
                    result['revisit'] = self._old(task-1)
            else:
                check(event['kind']=='audit' and self.lessons[task]['ids']==event['ids'],'检查目标不符')
                result = dict(revisit=self._old(task))
        except Pause:
            return False
        check(event['pending'] is None and self.index==len(event['rows']),'仍有未核对的判词')
        result['models'] = model_digest(self.actors)
        if event['end'] is None:
            event['end'] = result
            self.save()
            self.show('本次结果\n'+report(dict(courses=[event])))
        else:
            check(result==event['end'],'重放未能恢复原结果，已停止')
        return True


def main() -> int:
    parser = argparse.ArgumentParser(description='E39 离线真人指导棋和双学生盲评')
    parser.add_argument('--file',type=Path,required=True,help='当前用户的独立私有存档')
    parser.add_argument('--new',action='store_true',help='新建，不覆盖已有文件')
    parser.add_argument('--seed',type=int,default=39101,help='新建时的随机种子')
    parser.add_argument('--checks',type=int,default=4,help='新建时每组盲评题数 1 至 24')
    parser.add_argument('--report',action='store_true',help='只查看已经写入的结果，不恢复教学')
    parser.add_argument('--json',action='store_true',help='输出汇总数字，不导出原始判词')
    args = parser.parse_args()
    try:
        check(not (args.new and (args.report or args.json)),'查看报告时不能新建')
        room = Classroom(args.file,new=args.new,seed=args.seed,checks=args.checks)
        if args.report or args.json:
            print(json.dumps(summary(room.data),ensure_ascii=False) if args.json else report(room.data))
            return 0
        if not room.resume():
            return 0
        print(phrases())
        print(f"每组盲评 {room.data['checks']} 题。请按自己的稳定偏好回答，盲评不会更新学生。")
        while True:
            print(room.status())
            cmd = input('new 时间号 空间号 / audit 课号 / list / report / words / q > ').split()
            if cmd==['q']:
                return 0
            if cmd==['list']:
                for n,item in enumerate(room.lessons,1):
                    print(n,*key_of(item['ids']))
            elif cmd==['report']:
                print(report(room.data))
            elif cmd==['words']:
                print(phrases())
            elif len(cmd)==3 and cmd[0]=='new' and all(v.isdecimal() and len(v)<=2 for v in cmd[1:]):
                ids = list(map(int,cmd[1:]))
                if not all(1<=j<=12 for j in ids):
                    print('时间和空间编号均须在 1 至 12 之间。')
                elif key_of(ids) in room.actors[0].book.keys:
                    print('这门课已封存，可用 list 查看课号，再用 audit 加测。')
                elif not room.new_course(ids):
                    return 0
            elif len(cmd)==2 and cmd[0]=='audit' and cmd[1].isdecimal() and len(cmd[1])<=3:
                n = int(cmd[1])
                if not 1<=n<=len(room.lessons):
                    print('无此课号，请先用 list 查看。')
                elif not room.review(n):
                    return 0
            else:
                print('例如 new 9 10，或 audit 1。')
    except (EOFError,KeyboardInterrupt):
        print('\n已暂停。去掉 --new 重开同一文件即可继续。')
        return 0
    except (OSError,ValueError,TypeError,ArithmeticError,RuntimeError,AssertionError,KeyError,IndexError) as exc:
        print(f'未能继续课堂。{exc}',file=sys.stderr)
        return 2


if __name__=='__main__':
    raise SystemExit(main())
