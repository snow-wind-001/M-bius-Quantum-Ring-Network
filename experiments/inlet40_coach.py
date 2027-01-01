"""Local E40 teacher. Label one sealed panel for an entire learning curve."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from experiments import sound39_coach as old
from experiments.sound39_coach import (
    ROOT, Pause, billed, check, env, independent, key_of, model_digest, packed,
    position, predict, ratio, read_file, score, tally, threshold, training,
)
from mqr.studies.inlet40_student import Learner


FORMAT = 'inlet40/1'
DEFAULT_SEED = 40101


def contract() -> str:
    """Include the student and the underlying E39 boards, language scores and storage code."""
    files = [Path(__file__), ROOT/'mqr/studies/inlet40_student.py',
             ROOT/'mqr/studies/inlet40_features.py',
             ROOT/'experiments/dune_engine.py', ROOT/'experiments/prism_engine.py']
    return sha256(old.contract().encode()+b''.join(sha256(p.read_bytes()).digest() for p in files)).hexdigest()


def summary(data: dict) -> dict:
    """All completed lessons, including skipped checks and unsuccessful prefixes."""
    result = old.summary(data)
    lessons = result['lessons']
    for lesson in lessons:
        lesson['later'] = 0
        lesson['worst_pp'] = [None, None]
    for event in data['courses']:
        end = event['end']
        if end is None or event['kind'] != 'new':
            continue
        lesson = lessons[event['task']]
        lesson.update(stop_opportunity=end['stop_opportunity'], old_hits=end['old_hits'])
        for previous, hits in enumerate(end['old_hits']):
            base = lessons[previous]
            base['later'] += 1
            sealed = base['scores']['after']
            if sealed['paid']:
                for i in range(2):
                    loss = 100. * (sealed['hits'][i]-hits[i]) / sealed['paid']
                    base['worst_pp'][i] = max(base['worst_pp'][i] or 0., loss)
    result['per_panel'] = data['checks']
    result['total_paid'] = sum(row['paid'] for row in result['costs'].values())
    return result


def report(data: dict) -> str:
    """Fixed-panel outcomes share one label bill. Re-evaluation adds no new examples."""
    result = summary(data)
    lines = ['命中数按 继承经验 ／ 同题重学 排列，课前和结课用同一套盲题。']
    for k,title in (('teaching','教学'), ('checks','盲评')):
        row = result['costs'][k]
        lines.append(f"{title}已处理 {row['offered']} 题，有效 {row['paid']}，跳过 {row['skipped']}。")
    lines.append(f"共收到 {result['total_paid']} 条有效回答，两人共用，重复评分不增加费用。")
    if result['unfinished']:
        lines.append('有一项操作未结束，重新打开可继续。待答题尚未计入。')
    for lesson in result['lessons']:
        t, values = lesson['stop_opportunity'], lesson['scores']
        stop = '未触发主动停问' if t is None else f'第 {t} 次行动起停问'
        lines.append(f"第 {lesson['course']} 课 · {' ／ '.join(key_of(lesson['ids']))} · "
                     f"教学 {values['teach']['paid']} 次，{stop}。")
        lines.append(f"  课前 {ratio(values['before'])}，结课 {ratio(values['after'])}。")
        failed = '未达' if values['after']['paid'] else '无回答'
        def fmt(item):
            return failed if item is None else str(item)
        stable = ' ／ '.join(fmt(x['stable']) for x in values['n80'])
        loss = ' ／ '.join('未测' if x is None else f'{x:.2f}' for x in lesson['worst_pp'])
        lines.append(f"  保持 80% 至结课所需教学次数 {stable}。后续 {lesson['later']} 课最大跌幅（百分点） {loss}。")
    for v in result['visits']:
        lines.append(f"回访第 {v['course']} 课，间隔 {v['after_lessons']} 课。新题 {ratio(v['fresh'])}。")
    return '\n'.join(lines)


class Classroom(old.Classroom):
    """Private, replayable sessions with all exam labels deferred until model sealing."""

    def __init__(self, path: Path, *, new: bool = False, seed: int = DEFAULT_SEED, checks: int = 4):
        check(not path.resolve().is_relative_to(ROOT), '个人记录请放在工程目录外')
        self.path = path
        self.version = None
        self.digest = contract()
        self.language = env.lang.load()
        self.actors = Learner('bank'), Learner('solo')
        if new:
            check(type(seed) is int and 0<=seed<10**8 and type(checks) is int and 1<=checks<=24,
                  '检查题数须为 1 到 24，种子须在 0 到 99999999 之间')
            self.data = dict(format=FORMAT, contract=self.digest, seed=seed, checks=checks, courses=[])
            self.save()
        else:
            raw = read_file(path)
            wrapper = json.loads(raw)
            self.data = wrapper['data']
            check(self.data['format']==FORMAT and self.data['contract']==self.digest and
                  wrapper['sha256']==sha256(packed(self.data)).hexdigest(),
                  '课堂版本或摘要不符，已停止写入')
            self.version = sha256(raw).digest()
        self.courses = self.data['courses']
        self.lessons = []
        self.seen = set()
        self.blind = set()
        self.ready = False

    def next_ids(self) -> list[int] | None:
        """The next untouched public phrase pair in the seeded nine-lesson curriculum."""
        for _,words,_ in env.curriculum(self.data['seed']):
            if words not in self.actors[0].book.keys:
                return [old.TIME.index(words[0])+1, old.SPACE.index(words[1])+1]
        return None

    def _prefix(self, exam: list, slot: int, key: tuple | None) -> list:
        """Commit every prefix on disk before the teacher sees the first blind question."""
        frozen = model_digest(self.actors)
        answers = [predict(self.actors,d['x'],key) for d in exam]
        check(frozen==model_digest(self.actors),'盲评改变了学习状态')
        token = sha256(packed([self.panel_id,slot,key,answers])).hexdigest()
        records = self.event.setdefault('prefixes',[])
        if slot<len(records):
            check(records[slot]==token,'盲评前缀无法复现')
        else:
            check(slot==len(records) and self.event['end'] is None and self.event['pending'] is None,
                  '缺少此前的盲评承诺')
            records.append(token)
            self.save()
        return answers

    def _lesson(self, event: dict) -> dict:
        task = event['task']
        check(task==len(self.lessons),'课程顺序不一致')
        words = key_of(event['ids'])
        query = tuple(self.language[w] for w in words)
        for actor in self.actors:
            actor.begin(words)
        n = self.data['checks']
        exam = [independent(self.data['seed'],task,'inlet40',task,i,words,query,self.seen)
                for i in range(n)]
        self.blind.update(position(d['current']) for d in exam)
        self.panel_id = sha256(packed([words,[(d['history'],d['points']) for d in exam]])).hexdigest()
        prefixes = [self._prefix(exam,0,None)]
        bank = self.actors[0]
        actions, histories, orders = [], [], []
        for step,d in enumerate(training(bank,self.data['seed'],task,words,query,histories),1):
            stone = position(d['current'])
            check(stone not in self.blind,'教学与盲评棋面重合')
            self.seen.add(stone)
            pair = predict(self.actors,d['x'],None)
            check(pair[0]==d['action'] and d['points'][pair[0]]==d['played'],'教学动作未提前提交')
            actions.append([d['points'][:2],d['played'],pair,d['buy'],d['gain']])
            if not d['buy']:
                continue
            check(bank.stopped_at is None,'停问后又请求了教学')
            row = self._receive(d,task,'teach',step,16,pair)
            orders.append(row)
            if row['bit']>=0:
                for actor in self.actors:
                    actor.update(d['x'][1]-d['x'][0],row['bit'])
                prefixes.append(self._prefix(exam,len(prefixes),None))
        check(len(actions)==16 and len(histories)==2,'教学对局不完整')
        stopped = None if bank.stopped_at is None else int(bank.stopped_at)+1
        for actor in self.actors:
            check(len(actor.cards)==len(prefixes)-1,'教学回执数不符')
            actor.seal()
        final = self._prefix(exam,len(prefixes),words)
        check(len(event['prefixes'])==len(prefixes)+1,'盲评前缀数不符')
        # The deployed student provides the last point in the curve.
        prefixes[-1] = final
        frozen = model_digest(self.actors)
        rows = [self._receive(d,task,'after',i+1,n,final[i]) for i,d in enumerate(exam)]
        panel = [(d['x'],r['bit']) for d,r in zip(exam,rows,strict=True)]
        curve = [tally([dict(bit=row['bit'],pred=p) for p,row in zip(preds,rows,strict=True)])
                 for preds in prefixes]
        checks = [score(self.actors,item['panel'],key_of(item['ids']))['hits'] for item in self.lessons]
        check(model_digest(self.actors)==frozen and tally(rows)==curve[-1],'盲评状态不一致')
        self.lessons.append(dict(ids=event['ids'],after=curve[-1],panel=panel))
        return dict(before=curve[0],after=curve[-1],curve=curve,n80=threshold(curve),teach=tally(orders),
                    stop_opportunity=stopped,played=len(actions),old_hits=checks,
                    trajectory=sha256(packed([histories,actions])).hexdigest())

    def _execute(self, i: int, event: dict, ask, show) -> bool:
        self.occasion,self.event,self.index = i,event,0
        self.ask,self.show = ask,show
        task = event['task']
        try:
            if event['kind']=='new':
                result = self._lesson(event)
                if (task+1)%3==0:
                    result['revisit'] = self._old(task//3)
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
            self.show(report(self.data))
        else:
            check(result==event['end'],'恢复结果与原记录不符')
        return True


def main() -> int:
    parser = argparse.ArgumentParser(description='E40 真人指导棋与低开销盲评')
    parser.add_argument('--file',type=Path,required=True,help='工程外的私有存档')
    parser.add_argument('--new',action='store_true',help='新建，不覆盖已有文件')
    parser.add_argument('--seed',type=int,default=DEFAULT_SEED,help='新建时的随机种子')
    parser.add_argument('--checks',type=int,default=4,help='新建时每组盲题数 1 至 24')
    output = parser.add_mutually_exclusive_group()
    output.add_argument('--report',action='store_true',help='只读成绩')
    output.add_argument('--json',action='store_true',help='只读分项统计')
    args = parser.parse_args()
    try:
        check(not (args.new and (args.report or args.json)),'查看报告时不能新建')
        room = Classroom(args.file,new=args.new,seed=args.seed,checks=args.checks)
        if args.report or args.json:
            print(json.dumps(summary(room.data),ensure_ascii=False) if args.json else report(room.data))
            return 0
        if not room.resume():
            return 0
        print('每课两盘，共 16 次行动。按 1 或 2 点评，s 跳过，q 暂停。结课盲评不参与学习。')
        print('next 使用九课固定顺序，words 查看 12 条时间短语和 12 条空间短语。')
        while True:
            m = room.data['checks']
            n = m*(1+int((len(room.lessons)+1)%3==0))
            print(room.status(),f'下节课含 {n} 道盲题，单次加测 {m} 道。')
            cmd = input('next / new 时间号 空间号 / audit 课号 / list / report / words / q > ').split()
            if cmd==['q']:
                return 0
            if cmd==['list']:
                for i,item in enumerate(room.lessons,1):
                    print(i,*key_of(item['ids']))
            elif cmd==['report']:
                print(report(room.data))
            elif cmd==['words']:
                print(old.phrases())
            elif cmd==['next']:
                ids = room.next_ids()
                if ids is None:
                    print('九组预定短语已学完，可以加测旧课或指定其他短语组合。')
                elif not room.new_course(ids):
                    return 0
            elif len(cmd)==3 and cmd[0]=='new' and all(s.isdecimal() and len(s)<=2 for s in cmd[1:]):
                ids = list(map(int,cmd[1:]))
                if not all(1<=x<=12 for x in ids):
                    print('时间和空间编号均须在 1 到 12 之间。')
                elif key_of(ids) in room.actors[0].book.keys:
                    print('已有课程可用 audit 加测。')
                elif not room.new_course(ids):
                    return 0
            elif len(cmd)==2 and cmd[0]=='audit' and cmd[1].isdecimal() and len(cmd[1])<=3:
                number = int(cmd[1])
                if not 1<=number<=len(room.lessons):
                    print('无此封存课')
                elif not room.review(number):
                    return 0
            else:
                print('输入 next 开始下一课，或用 new 9 10 指定一对短语。')
    except (EOFError,KeyboardInterrupt):
        print('\n已暂停。去掉 --new 重开同一文件即可继续。')
        return 0
    except (OSError,ValueError,TypeError,ArithmeticError,RuntimeError,AssertionError,KeyError,IndexError) as exc:
        print(f'未能继续课堂。{exc}',file=sys.stderr)
        return 2


if __name__=='__main__':
    raise SystemExit(main())
