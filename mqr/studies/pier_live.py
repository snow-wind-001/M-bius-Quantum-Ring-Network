"""E35. A private paired classroom. Test labels never enter either learner."""

from __future__ import annotations

from hashlib import sha256
import random
from time import perf_counter_ns

import numpy as np

from experiments import loom_classroom as room
from experiments.prism_query import LEFT, RIGHT, options
from mqr.studies.loom_filter import OrthogonalDelay, unit
from mqr.studies.quay_late import Late
from mqr.studies.quay_memory import text_key


def candidate(channels: dict, addresses: dict, variant: str):
    """Factory contract is the E34D Late interface, including select and force."""
    if variant=='aim':
        return Late(channels,addresses,'aim')
    from mqr.studies.pier_student import Pier, Policy
    if variant=='spread':
        # Disable the Pier overrides. Late.select keeps J after purchase twelve.
        return Pier(channels,addresses,variant='spread',config=Policy())
    return Pier(channels,addresses,variant=variant)


def identity(event: dict, name: str, actual, recording: bool) -> None:
    """Verify replay without asking any model or opponent to reconstruct past outputs."""
    if recording:
        event[name] = actual
    elif event[name]!=actual:
        raise ValueError('回放与已提交记录不一致')


def private_course(seed: int, index: int) -> int:
    """Independent per-course assignment from a private, randomly initialized journal seed."""
    return random.Random(f'arm/{seed}/{index}').randrange(2)


class Tutor:
    """Controller 0 is experienced. Controller 1 starts each new task from the cold prior."""

    def __init__(self, seed: int, policy: str = 'aim', tests: int = 8, factory=None):
        if not 1<=tests<=128:
            raise ValueError('盲测题数应在 1 到 128 之间')
        self.seed,self.policy,self.tests = seed,policy,tests
        self.channels,self.cache = {},{}
        self.pair = [(factory or candidate)(self.channels,{},policy),Late(self.channels,{},'cold')]
        self.used = set()
        self.phase = 'idle'
        self.current = self.question = None
        self.key = None
        self.counter = 0
        self.trained = self.answered = 0
        self.games = self.skipped = 0
        self.issued = self.scored = self.declined = 0
        self.closed = 0

    def view(self) -> dict:
        """Explicit public allowlist. No arm, answers, recommendations, test scores or seeds."""
        return dict(phase=self.phase,number=self.counter,current=self.current,
                    total=self.trained,games=self.games,paid=self.answered,skips=self.skipped,
                    issued=self.issued,scored=self.scored,declined=self.declined,
                    size=self.tests,closed=self.closed,pending=self.question is not None,
                    last=self.question)

    def begin(self, e: dict, live) -> None:
        if self.phase!='idle' or self.counter>=36:
            raise ValueError('必须完成上一课且本册未满 36 门')
        text = e.get('text')
        if not isinstance(text,list) or len(text)!=2 or any(
                type(v) is not str or not 0<len(v.strip())<=120 for v in text):
            raise ValueError('请输入两段描述，各 1 至 120 个字')
        key = tuple((j,v.strip()) for j,v in enumerate(text))
        if key in self.used:
            raise ValueError('原文已使用，请换一组新描述')
        self.used.add(key)
        self.current = [v for j,v in key]
        self.key = key
        self.controller = private_course(self.seed,self.counter)
        identity(e,'arm',self.controller,live is not None)
        self.counter += 1
        start = perf_counter_ns()
        room.whitening()
        if live is not None:
            e['prepare_ns'] = perf_counter_ns()-start
        start = perf_counter_ns()
        for j,v in key:
            if (j,v) not in self.cache:
                if live is not None:
                    e[str(j)] = np.asarray(live.encode(j,v),float).tolist()
                x = np.asarray(e[str(j)],float)
                if x.shape!=(6,) or not np.isfinite(x).all():
                    raise ValueError('文本通道无效')
                self.cache[j,v] = x
                self.channels[j,v] = int(x.argmax())
        address = text_key(*(self.cache[p] for p in key))
        if live is not None:
            e['encode_ns'] = perf_counter_ns()-start
        for learner in self.pair:
            learner.addresses[key] = address.copy()
            if not learner.listen(key):
                raise ValueError('新课不可重用已封存原文')
        self.phase = 'train'
        self.trained = self.answered = self.games = self.skipped = 0
        self.issued = self.scored = self.declined = 0
        self.forbidden = set()
        self.totals = [s.paid for s in self.pair]

    def context(self, b, probe: list) -> dict:
        """Pre-action board and public history, including every required lag."""
        return dict(board=b.board.copy(),history=b.move_history.copy(),probe=probe.copy())

    def ask(self, e: dict, live) -> None:
        if self.phase!='train' or self.trained>=32:
            raise ValueError('本课教学未开始或已完成')
        game,t = divmod(self.trained,16)
        nonce = self.seed*1000+2*self.counter+game
        if t==0:
            self.rng = random.Random(nonce)
            self.board = room.prefix(self.rng)
            self.ring = OrthogonalDelay()
            for p in self.board.move_history:
                self.ring.push(p)
        b = self.board
        self.forbidden.add(b.position_key())
        actual = room.menu(b,self.rng,2)
        start = perf_counter_ns()
        past = self.ring.query(room.LAGS)
        if past != [b.move_history[-i] for i in room.LAGS]:
            raise ValueError('历史位置错误')
        white = room.whitening()
        x = room.raw(b,actual,past)@white
        host,shadow = self.pair[self.controller],self.pair[1-self.controller]
        choice,ask = host.propose(x)
        probe = actual
        comparison = x
        if ask:
            pts,contrasts = options(b,actual,past,100*nonce+t,white)
            best = host.select(contrasts,100*nonce+t+97000000)
            probe = [pts[LEFT[best]],pts[RIGHT[best]]]
            comparison = contrasts[best]
        stop = perf_counter_ns()
        other,_ = shadow.propose(x,force=True)
        if ask:
            shadow.pending = (True,shadow.belief.predict(unit(comparison)))
            self.question = self.context(b,probe)
        else:
            host.settle(None)
            shadow.settle(None)
        end = perf_counter_ns()
        actual_move = actual[int(choice)]
        proof = dict(board=sha256(bytes(b.move_history)).hexdigest(),actual=actual,
                     probe=probe if ask else [],black=actual_move,other=actual[int(other)],
                     asked=bool(ask),changed=bool(ask and probe!=actual))
        identity(e,'train',proof,live is not None)
        b.play(actual_move)
        if live is not None:
            before = perf_counter_ns()
            e['white'] = live.reply(b.copy())
            e['white_ns'] = perf_counter_ns()-before
            e['policy_ns'],e['shadow_ns'] = stop-start,end-stop
        if type(e['white']) is not int or not 0<=e['white']<100:
            raise ValueError('白方动作无效')
        b.play(e['white'])
        self.ring.push(actual_move)
        self.ring.push(e['white'])
        self.trained += 1
        if t==15:
            b.play(100)
            b.play(100)
            if not b.game_over or len(b.move_history)!=66:
                raise ValueError('棋局未完成')
            self.games += 1

    def seal(self, e: dict, recording: bool) -> None:
        if self.phase!='train' or self.trained!=32 or self.games!=2:
            raise ValueError('每课需完成两盘共 32 个决策')
        for i,s in enumerate(self.pair):
            if s.paid-self.totals[i]!=self.answered or s.belief.n!=self.answered:
                raise ValueError('实付与更新数不一致')
            s.seal()
            if (self.key in s.memory.keys)!=(self.answered>0):
                raise ValueError('封存与有效反馈数不一致')
        identity(e,'storage',[s.memory.nbytes for s in self.pair],recording)
        self.phase = 'exam'
        self.exam_boards = set()

    def test(self, e: dict, recording: bool) -> None:
        if self.phase!='exam' or self.issued>=self.tests:
            raise ValueError('请先封存教学或完成当前盲测')
        # The test RNG never consumes the training or assignment RNG.
        rng = random.Random(f'exam/{self.seed}/{self.counter}/{self.issued}')
        for _ in range(100):
            board = room.prefix(rng)
            for _ in range(2*rng.randrange(16)):
                board.play(room.menu(board,rng,1)[0])
            position = board.position_key()
            if position not in self.forbidden and position not in self.exam_boards:
                self.exam_boards.add(position)
                break
        else:
            raise ValueError('无法生成独立盲测棋面')
        query = room.menu(board,rng,2)
        x = room.raw(board,query,[board.move_history[-i] for i in room.LAGS])@room.whitening()
        guesses = []
        for s in self.pair:
            # Never invoke listen, propose, settle or an encoder in a blind assessment.
            w = s.memory.read([self.key],s.addresses)[0] if self.answered else np.zeros(12)
            guesses.append(int(w@x>0.))
        self.question = self.context(board,query)
        identity(e,'exam',dict(board=sha256(bytes(board.move_history)).hexdigest(),
                              pair=query,predictions=guesses),recording)
        self.issued += 1

    def reply(self, e: dict, recording: bool) -> None:
        skip = e['op']=='skip'
        if e['op'] not in ('mark','skip') or (not skip and type(e.get('correct')) is not bool):
            raise ValueError('请选择甲、乙或跳过')
        label = None if skip else e['correct']
        if self.phase=='train':
            durations = []
            for s in self.pair:
                start = perf_counter_ns()
                s.settle(label)
                durations.append(perf_counter_ns()-start)
            if recording:
                e['settle_ns'] = durations
            self.answered += int(not skip)
            self.skipped += int(skip)
        else:
            self.scored += int(not skip)
            self.declined += int(skip)
        self.question = None

    def apply(self, e: dict, live=None) -> None:
        op = e['op']
        if self.question is not None:
            self.reply(e,live is not None)
        elif op=='begin':
            self.begin(e,live)
        elif op=='ask':
            self.ask(e,live)
        elif op=='seal':
            self.seal(e,live is not None)
        elif op=='test':
            self.test(e,live is not None)
        elif op=='finish' and self.phase=='exam' and self.issued==self.tests:
            self.phase = 'idle'
            self.current = self.key = None
            self.closed += 1
        else:
            raise ValueError('当前步骤不接受这一操作')
