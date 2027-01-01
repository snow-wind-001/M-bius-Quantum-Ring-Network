"""E45 private terminal. A committed move precedes each optional human preference."""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

import numpy as np

from experiments import berth_text, crossing42_live as previous
from experiments.estuary38_coach import ROOT, check, coord, diagram, env, packed, read_file
from experiments.inlet40_words_live import WEIGHTS
from experiments.strait41_live import VALUES, name
from mqr.studies.soundings45_fusion import Fusion

FORMAT = 'soundings45-private/1'
POLICY = 'both'
GUIDE = '''/time 青 请比较候选点上下左右邻点的平均归属
青是您私下定义的时间简称，含义可为当前、四手变化或八手变化。
每课一盘，请私下选定关注黑方或白方。把本课简称、含义、区域要求和棋色自行记下。
只把区域说明交给本机 Qwen。请勿写入简称含义、目标方或个人信息。
请根据落子前的棋面，选择该方归属更高或从指定时刻至今增加更多的点。
每盘八次指定行动，每课最多四次有效教学。1 或 2 答复，s 跳过，q 暂停。
/audit 1 按第一课原约定回访一盘，不更新。/report 查看，/help 帮助，/q 退出。'''


def _predictor():
    import torch
    from experiments.soundings45_fusion import Grid

    torch.set_num_threads(1)
    return Grid('more',device='cpu')


def local_encoder(device: str):
    """Load a single local frozen Qwen for public spatial clauses only."""
    from experiments.bridge_minicpm import sha256 as model_sha
    from experiments.loom_encode import DEFAULT_MODEL, Encoder, torch

    check(model_sha(DEFAULT_MODEL/'model.safetensors') == WEIGHTS, 'Qwen 权重版本不匹配')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    return Encoder(device)


def clause(text: str) -> str:
    """Keep exact wording for retrieval, excluding leading and trailing whitespace."""
    value = text.strip()
    check(1 <= len(value) <= 256 and value.isprintable(), '请输入 1 至 256 个可显示字符的区域说明')
    return value


def parse(encoder, text: str) -> list[float]:
    """Three finite logits from the public clause. No nickname or teacher bit is sent."""
    scores = np.asarray(berth_text.encode(encoder,1,clause(text)),float)
    check(scores.shape==(3,) and np.isfinite(scores).all(), '区域分数无效')
    return scores.tolist()


def fingerprint(weights: dict) -> str:
    """Bind the journal to the CLI, grid, language and posterior implementations."""
    files = [Path(__file__), ROOT/'experiments/soundings45_fusion.py',
             ROOT/'mqr/studies/soundings45_fusion.py', ROOT/'mqr/studies/crossing42_shape.py',
             ROOT/'experiments/dune_engine.py', ROOT/'experiments/prism_engine.py']
    hashes = [sha256(p.read_bytes()).hexdigest() for p in files]
    return sha256(packed([FORMAT,POLICY,previous.fingerprint(weights),hashes])).hexdigest()


def model_id(student: Fusion) -> str:
    """Include every live posterior, paid delta, assignment and protected block."""
    active = None
    if student.active is not None:
        active = [student.active,student.count,student.post.tolist(),
                  [c.tolist() for c in student.cards]]
    return sha256(packed([student.mode,student.aliases,student.latest,
                          [b.tolist() for b in student.blocks],active])).hexdigest()


def display(event: dict, decision: dict) -> str:
    """Show only pre-action boards and the two candidate points, without an answer hint."""
    pair = decision['pair']
    past = decision['prefix']
    title = f"回访第 {event['review']} 课，沿用原约定" if event['review'] else '教学'
    lines = [f"{title}，第 {decision['turn']+1} 次判断。时间简称 {event['label']}，"
             f"区域句编号 {event['word'][:10]}。",
             '当前、四手前、八手前，均在本次落子前。X 黑，O 白。']
    boards = [diagram(tuple(env.restore(past[:len(past)-lag]).board),pair) for lag in (0,4,8)]
    lines.extend('   '.join(row) for row in zip(*boards,strict=True))
    lines.append(f'1 = {coord(pair[0])}，2 = {coord(pair[1])}。学生已落子，答复后揭示。')
    return '\n'.join(lines)


def bill(event: dict) -> dict:
    """Separate delivered feedback, active updates, skipped prompts and free actions."""
    rows = event['rows']
    received = [r for r in rows if r['bit'] in (0,1)]
    return dict(replies=len(received),
                correct=sum(r['bit']==r['decision']['action'] for r in received),
                updates=sum(r['step'] is not None for r in rows),
                skipped=sum(r['bit']==-1 for r in rows),free=sum(r['bit']==-2 for r in rows))


class Room(previous.Room):
    """One E45 student per private, atomic E41-style journal. No reference engine."""

    def __init__(self, path: Path, *, new: bool=False, seed: int=45071):
        self.path = path.expanduser()
        check(not self.path.resolve().is_relative_to(ROOT),'请将个人记录保存在工程外')
        self.predictor = _predictor()
        weights = dict(qwen=WEIGHTS,more=self.predictor.fingerprints.copy())
        contract = fingerprint(weights)
        self.version = None
        if new:
            self.data = dict(format=FORMAT,policy=POLICY,contract=contract,weights=weights,
                             seed=seed,events=[])
        else:
            raw = read_file(self.path)
            saved = json.loads(raw)
            self.data = saved['data']
            check(self.data['format']==FORMAT and self.data['policy']==POLICY,
                  '仅接受 E45 联合学习个人课堂档案')
            check(self.data['contract']==contract and self.data['weights']==weights
                  and saved['sha256']==sha256(packed(self.data)).hexdigest(),
                  '档案版本、参数或校验不匹配')
            self.version = sha256(raw).digest()
        self.seed = self.data['seed']
        self.events = self.data['events']
        check(type(self.seed) is int and 0<=self.seed<10**8 and type(self.events) is list,
              '无效的种子或教学日志')
        self.student = Fusion(POLICY)
        self.lessons = []
        self.games = 0
        self.ready = False
        self._opened = False
        if new:
            self.save()

    def resume(self, ask=input, show=print, *, readonly: bool=False) -> bool:
        """Rebuild once. A read-only instance cannot later append a new lesson."""
        check(not self._opened,'请重新打开文件再恢复')
        self._opened = True
        done = super().resume(ask,show,readonly=readonly)
        self.ready = done and not readonly
        return done

    def start(self, label: str, text: str, scores: list[float], ask=input, show=print) -> bool:
        """Begin one game with a private time key and three public language logits."""
        name(0,label)
        word = sha256(clause(text).encode()).hexdigest()
        x = np.asarray(scores,float)
        check(x.shape==(3,) and np.isfinite(x).all(),'无效的语义分数')
        return self._add(dict(label=label,word=word,scores=x.tolist(),review=0),ask,show)

    def review(self, lesson: int, ask=input, show=print) -> bool:
        """Recall an old course by one-based ID without opening a learning context."""
        check(type(lesson) is int and 1<=lesson<=len(self.lessons),'请使用已封存的课号')
        old = self.lessons[lesson-1]
        event = {k:old[k] for k in ('label','word','scores')}
        return self._add(dict(**event,review=lesson),ask,show)

    def _answer(self, event: dict, decision: dict, delta: np.ndarray,
                ask, show, readonly: bool) -> bool:
        rows = event['rows']
        k = decision['turn']
        prompt = bool(event['review']) or decision['buy']
        if k==len(rows):
            check(event['end'] is None,'缺少封课记录')
            if readonly:
                return False
            rows.append(dict(decision=decision,bit=None if prompt else -2,step=None))
            self.save()
        row = rows[k]
        check(packed(row['decision'])==packed(decision),'落子、购题或课前记忆不一致')
        pending = row['bit'] is None
        if pending:
            check(prompt and k+1==len(rows) and row['step'] is None and event['end'] is None,
                  '未答问题次序错误')
            if readonly:
                return False
            show(display(event,decision))
            status = '回访不更新' if event['review'] else f"已答 {decision['paid_before']}/4"
            while True:
                reply = ask(f'{status}。选择 1 / 2，s 跳过，q 暂停 > ').strip().lower()
                if reply=='q':
                    return False
                if reply in ('1','2','s'):
                    break
            row['bit'] = -1 if reply=='s' else int(reply)-1
        bit = row['bit']
        check(type(bit) is int and (bit in (-1,0,1) if prompt else bit==-2),'答复记录无效')
        step = None
        if decision['buy'] and bit>=0:
            change = self.student.update(delta,bit)
            step = dict(change=change,model=model_id(self.student),post=self.student.post.tolist())
        if pending:
            row['step'] = step
            self.save()
            change = f"。后验位移 {step['change'][0]:.4f}" if step else '。未更新'
            show(f"学生选择 {decision['action']+1}{change}。")
        check(packed(row['step'])==packed(step),'更新无法重现')
        return True

    def _run(self, event: dict, ask, show, readonly: bool) -> bool:
        name(0,event['label'])
        word = event['word']
        check(type(word) is str and len(word)==64 and all(c in '0123456789abcdef' for c in word),
              '区域句索引无效')
        scores = np.asarray(event['scores'],float)
        check(scores.shape==(3,) and np.isfinite(scores).all(),'语义分数无效')
        review = event['review']
        check(type(review) is int and 0<=review<=len(self.lessons),'无效课号')
        before = deepcopy(self.student)
        if review:
            old = self.lessons[review-1]
            check(all(event[k]==old[k] for k in ('word','scores','label')),'回访错课')
        else:
            self.student.begin(event['label'],word,scores)
        n = self.games
        board,_ = env.beginning(23000000+self.seed,n,None)
        style = random.Random(f'private45/{self.seed}/{n}').randrange(3)
        opts = random.Random(941000000+self.seed*100+n)
        visits = np.zeros(100,int)
        while not board.game_over:
            depth = len(board.move_history)
            check(depth<424,'未完成双停')
            if depth not in env.TIMES:
                board.play(env.prism_engine.old.filler(board,style,opts,visits))
                continue
            k = env.TIMES.index(depth)
            pts = env.menu(board,random.Random(951000000+self.seed*1000+n*10+k),16)
            prefix = board.move_history.copy()
            x = self.predictor.menu(prefix,0,-1,pts)
            ij,action,buy,gain = self.student.choose(x,pts,review-1 if review else None)
            check(not (review and buy),'回访禁止教学')
            pair = [pts[j] for j in ij]
            board.play(pair[action])
            decision = dict(game=n,turn=k,prefix=prefix,pair=pair,action=action,buy=buy,
                            played=board.move_history[-1],before=model_id(self.student),
                            paid_before=0 if review else len(self.student.cards),
                            digest=sha256(packed([pts,x.tolist(),gain])).hexdigest())
            check(decision['played']==pair[action],'落子次序异常')
            if not self._answer(event,decision,x[ij[1]]-x[ij[0]],ask,show,readonly):
                return False
        check(board.move_history[-2:]==[100,100] and len(event['rows'])==8,'对局记录不完整')
        if readonly and event['end'] is None:
            return False
        spent = bill(event)
        index = review
        post = None
        if review:
            check(spent['updates']==0 and model_id(self.student)==model_id(before),'回访发生写入')
        elif self.student.cards:
            check(1<=spent['updates']==spent['replies']==len(self.student.cards)<=4,'教学计数异常')
            post = self.student.post.tolist()
            self.student.seal()
            index = len(self.lessons)+1
        else:
            self.student = before
        drift = 0.
        archive = [r['end']['post'] for r in self.lessons]
        if post is not None:
            archive.append(post)
        for j,prior in enumerate(archive):
            vector = np.asarray(prior)
            err = float(np.max(np.abs(self.student.recall(j)-(vector[:9]-vector[9:]))))
            check(err<1.e-10,'旧读出发生变化')
            drift = max(drift,err)
        end = dict(index=index,history=board.move_history,model=model_id(self.student),post=post,
                   drift=drift,bill=spent)
        if event['end'] is None:
            event['end'] = end
            self.save()
            if not review:
                show(f'已封存第 {index} 课。' if index else '未收教学答复，已恢复课前状态。')
        else:
            check(packed(event['end'])==packed(end),'封存记录无法重现')
        if post is not None:
            self.lessons.append(event)
        self.games += 1
        return True

    def report(self) -> str:
        """List decisions before feedback with a disjoint review ledger and posterior marginals."""
        lines = [f'已封存 {len(self.lessons)} 课，完成 {self.games} 盘，'
                 f'正交块 {len(self.student.blocks)}，学习数组 {self.student.memory()} 字节。']
        fees = [0,0]
        for event in self.events:
            spent = bill(event)
            fees[bool(event['review'])] += spent['replies']
            end = event['end']
            title = '未完成' if not end else ('回访' if event['review'] else '教学')+str(end['index'] or '未封存')
            lines.append(f"{title} {event['label']} ／ 区域句 {event['word'][:10]}，"
                         f"答复前命中 {spent['correct']}/{spent['replies']}，"
                         f"更新 {spent['updates']}，跳过 {spent['skipped']}。")
            if end and end['post'] is not None:
                p = np.array(end['post']).reshape(2,3,3)
                a,b = p.sum((0,2)),p.sum((0,1))
                lines.append(f'  结课推测  {VALUES[0][a.argmax()]} {a.max():.1%}，'
                             f'{VALUES[1][b.argmax()]} {b.max():.1%}。')
        lines.append(f'有效答复共 {sum(fees)} 次，教学 {fees[0]} 次，回访 {fees[1]} 次。')
        return '\n'.join(lines)


def main() -> int:
    cli = argparse.ArgumentParser(description='E45 时间与区域联合学习，私有终端课堂')
    cli.add_argument('--file',required=True,type=Path,help='工程外的独立私有文件')
    cli.add_argument('--new',action='store_true',help='新建档案，不覆盖现有文件')
    cli.add_argument('--report',action='store_true',help='只读重放所有行动和已付答复')
    cli.add_argument('--device',choices=('cuda','cpu'),default='cuda',help='仅用于 Qwen')
    cli.add_argument('--seed',type=int,default=45071)
    args = cli.parse_args()
    try:
        check(not (args.new and args.report),'只读报告不创建新文件')
        room = Room(args.file,new=args.new,seed=args.seed)
        if args.report:
            room.resume(readonly=True)
            print(room.report())
            return 0
        print(GUIDE)
        if not room.resume():
            return 0
        print(room.report())
        encoder = None
        while True:
            cmd = input('> ').split(maxsplit=2)
            if not cmd:
                continue
            if cmd==['/q']:
                return 0
            if cmd==['/help']:
                print(GUIDE)
                continue
            if cmd==['/report']:
                print(room.report())
                continue
            if cmd[0]=='/time' and len(cmd)==3:
                name(0,cmd[1])
                text = clause(cmd[2])
                if encoder is None:
                    encoder = local_encoder(args.device)
                scores = parse(encoder,text)
                print('区域句编号',sha256(text.encode()).hexdigest()[:10])
                if input('已私下确定目标方和时间含义后，输入 y 开课，其他键取消 > ').strip().lower()!='y':
                    continue
                if not room.start(cmd[1],text,scores):
                    return 0
            elif cmd[0]=='/audit' and len(cmd)==2 and cmd[1].isdecimal() and len(cmd[1])<=6:
                idx = int(cmd[1])
                if not 1<=idx<=len(room.lessons):
                    print('请输入已封存的课号。')
                    continue
                if not room.review(idx):
                    return 0
            else:
                print('可用 /time 简称 区域说明、/audit 课号、/report、/help 或 /q。')
                continue
            print(room.report())
    except (KeyboardInterrupt,EOFError):
        print('已暂停，重新打开档案可继续。')
    except (OSError,ValueError,TypeError,KeyError,IndexError,AssertionError,RuntimeError) as exc:
        print(f'停止操作。{exc}',file=sys.stderr)
        return 2
    return 0


if __name__=='__main__':
    raise SystemExit(main())
