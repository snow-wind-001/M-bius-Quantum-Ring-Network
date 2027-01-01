"""Joint inference of phrase polarity and private maps, with reversible block expansion."""
from __future__ import annotations

from dataclasses import dataclass
from math import log

import numpy as np

from mqr.studies.delta_agent import PERM_SCALE, permutation
from mqr.studies.delta_scale import Blocks, Block, key_vector
from mqr.studies.delta_teach import entropy, masks
from mqr.studies.delta_trust import RATES
from mqr.studies.keel_agent import Delay
from mqr.studies.shore_agent import DIM, GAIN, SIZE, direction, library

LIMIT = log(64.)


@dataclass
class Estimate:
    # E[s * X], E[X] and P(s = +1) for a one-hot matrix X and one polarity s.
    signed: np.ndarray
    address: np.ndarray
    positive: float
    paths: np.ndarray
    factor: float
    increment: float

    @property
    def risk(self) -> float:
        """MAP error on the joint polarity and target coordinate under uniform inputs."""
        best = (self.address+np.abs(self.signed)).max(axis=1)*.5
        return float(1.-best.mean())


class Lesson:
    """A fixed prior and sufficient statistics for one (name, sentence) over its lifetime."""
    def __init__(self, text: str, raw: float, sources: list, usage: dict,
                 share: float, fixed: bool = False):
        if not text or not np.isfinite(raw) or not 0.<share<1.:
            raise ValueError('Invalid language prior')
        self.text = text
        self.raw = float(raw)
        self.fixed = fixed
        self.share = share
        self.maps,self.source = library(sources)
        base = {w:usage.get(w,0.)+.06 for w,_ in sources}
        z = sum(base.values())
        freq = {w:v/z for w,v in base.items()}
        # Reserve one fifth of proposal mass for direct reuse when both classes exist.
        weights = np.array([.2*freq[p[0]] if len(p)==1 else .8*freq[p[0]]*freq[p[1]]
                            for p in self.source])
        self.prior = weights/weights.sum() if len(weights) else weights
        self.counts = np.zeros((SIZE,SIZE),dtype=np.int64)
        self.paid = 0
        self.log_ratio = 0.
        self.null = np.zeros(2)
        self.state = self.infer(self.counts,0)

    def prior_moments(self, row: np.ndarray, f: np.ndarray, idx: np.ndarray) -> tuple:
        """Unnormalized evidence and marginal moments by polarity."""
        lift = .08+7.36*f
        odds = self.prior*lift.prod(2)
        coeff = odds[:,:,None]/lift
        old = .08*row*coeff.sum(1)[:, :,None]
        for i in (0,1):
            np.add.at(old[i],(idx,self.maps),7.36*coeff[i]*f[i])
        return odds,old

    def infer(self, counts: np.ndarray, offset: int) -> Estimate:
        """Each cell counts near votes matching the observed preference (not correctness)."""
        signed = np.stack((counts,-counts)).astype(float)*GAIN
        maxima = signed.max(2,keepdims=True)
        numer = np.exp(signed-maxima)
        norms = numer.sum(2,keepdims=True)
        row = numer/norms
        # For the opposite direction support counts are n_i-counts. Sum_i n_i
        # equals the number of informative or uninformative receipts, not row maxima.
        logs = (maxima+np.log(norms)).sum((1,2))
        logs[1] += GAIN*offset
        mass0,m0 = permutation(row[0])
        mass1,m1 = permutation(row[1])
        b = PERM_SCALE*np.array([mass0,mass1])
        novel = .5*(1.+b)
        marginal = .5*(row+b[:,None,None]*np.stack((m0,m1)))
        n = len(self.maps)
        ratio = np.zeros(2)
        if n:
            idx = np.arange(SIZE)
            f = row[:,idx,self.maps]
            odds,old = self.prior_moments(row,f,idx)
            ratio = odds.sum(1)
            mixture = (1.-self.share)*marginal+self.share*old
            normal = (1.-self.share)*novel+self.share*ratio
        else:
            normal,mixture = novel,marginal
        increment = float(logs[0]-logs[1]+log(normal[0]/normal[1]))
        if self.fixed:
            alpha = float(self.raw>=0)
        else:
            alpha = 1./(1.+np.exp(-np.clip(self.raw+increment,-60.,60.)))
        weight = np.array([alpha,1.-alpha])/normal
        near,far = weight[:,None,None]*mixture
        posterior = self.share*(weight@odds) if n else np.empty(0)
        factor = float((weight@ratio)/(weight@novel))
        return Estimate(near-far,near+far,float(alpha),posterior,factor,increment)

    def propose(self, row: int, votes: np.ndarray, y: int) -> tuple:
        """Construct without committing. LR denominators use the same predicted polarity."""
        u = votes==y
        trial = self.counts.copy()
        trial[row] += u
        state = self.infer(trial,self.paid+1)
        signed_vote = 2.*u-1.
        p = .5+.44*self.state.signed[row]@signed_vote
        # Evaluate both possible fixed polarities of a random-address teacher.
        # Total null likelihood is maintained by the caller.
        return trial,state,log(p),float(signed_vote.mean())


class Bank(Blocks):
    """Protected signed responses, recoverable from the learned joint posterior."""
    def references(self, names: list[str]) -> np.ndarray:
        return np.stack([self.stats[w].state.signed.ravel() for w in names])

    def install(self, name: str, key: np.ndarray, lesson: Lesson, target: np.ndarray) -> None:
        if name in self.locations:
            raise ValueError('Already registered')
        x = key_vector(key)
        for i,b in enumerate(self.blocks):
            if len(b.names)>=DIM:
                continue
            keys = np.vstack((b.keys,x))
            if np.linalg.svd(keys,compute_uv=False)[-1]>=self.min_singular:
                names = b.names+[name]
                break
        else:
            if len(self.blocks)>=self.max_blocks:
                raise ValueError('保护空间已满，已登记技能保持不变')
            i,keys,names = len(self.blocks),x[None,:],[name]
        dual = direction(x,keys[:-1])
        response = target.reshape(1,-1)
        if len(names)>1:
            response = np.vstack((self.references(names[:-1]),response))
        w,err = self._fit(keys,response)
        if i==len(self.blocks):
            self.blocks.append(Block(keys,names,w))
        else:
            self.wakes += int(self.blocks[i].matrix is None)
            self.blocks[i] = Block(keys,names,w)
        self.locations[name] = i,len(names)-1
        self.stats[name] = lesson
        self._focus(i,name,dual,err)

    def write(self, target: np.ndarray) -> None:
        b = self.blocks[self.slot]
        j = self.locations[self.name][1]
        want = b.keys@b.matrix.T
        delta = (target.ravel()-want[j])[:,None]*self.dual
        want[j] = target.ravel()
        trial = b.matrix+delta
        drift = self._check(b.keys@trial.T,want)
        b.matrix = trial
        self.max_drift = max(self.max_drift,drift)
        self.updates += 1
        self.path += float(np.linalg.norm(delta))

    def read(self) -> np.ndarray:
        block = self.blocks[self.slot]
        key = block.keys[self.locations[self.name][1]]
        return (block.matrix@key).reshape(SIZE,SIZE)


@dataclass(frozen=True)
class Request:
    index: int
    pair: tuple[int,int]
    choice: int
    buy: bool
    reason: str


class Student:
    """One old/new controller, one resident block, at most four unconfirmed candidates."""
    lesson_type = Lesson

    def __init__(self, mode: str = 'joint', *, fifo: bool = False, max_blocks: int = 8):
        if mode not in ('joint','fixed','local','reset'):
            raise ValueError('Unknown mode')
        self.mode,self.fifo = mode,fifo
        self.bank = Bank(max_blocks=max_blocks)
        self.trust = np.full(len(RATES),1./len(RATES))
        self.usage,self.words,self.drafts = {},{},{}
        self.sealed = set()
        self.active = self.pending = None
        self.paid = self.steps = self.rejected = self.allocations = self.trial_steps = 0
        self.trial_path = 0.
        self.clear_board()

    def clear_board(self) -> None:
        if self.pending is not None:
            raise ValueError('Pending decision')
        self.delay = Delay(SIZE,self.fifo)

    def observe(self, p: int) -> None:
        self.delay.push(p)

    def _credit(self) -> None:
        w = self.active
        if w in self.sealed or w not in self.bank.stats:
            return
        t = self.bank.stats[w]
        if len(t.source):
            rate = self.trust*(1.-RATES+RATES*t.state.factor)
            self.trust = .85*rate/rate.sum()+.15/len(RATES)
            for path,credit in zip(t.source,t.state.paths,strict=True):
                for item in path:
                    self.usage[item] = self.usage.get(item,0.)+float(credit)
        self.words[t.text] = float(np.clip(self.words.get(t.text,0.)+t.state.increment,-15.,15.))
        self.sealed.add(w)

    def _old(self) -> list:
        if self.mode=='local':
            return []
        order = list(reversed(self.bank.stats))
        order.sort(key=lambda w:-self.usage.get(w,0.))
        return [(w,self.bank.stats[w].state.address.round(10).argmax(1)) for w in order[:16]]

    @property
    def committed(self) -> bool:
        return self.active in self.bank.stats

    @property
    def current(self) -> Lesson:
        if self.committed:
            return self.bank.stats[self.active]
        return self.drafts[self.active][1]

    @property
    def done(self) -> bool:
        return self.committed and self.current.state.risk<=.08

    def activate(self, name: str, key: np.ndarray, text: str, raw: float) -> None:
        if self.pending is not None:
            raise ValueError('请先结算当前回合')
        if not isinstance(name,str) or not name.strip() or not isinstance(text,str) or not text.strip():
            raise ValueError('请输入代号和指令')
        t = self.bank.stats.get(name) or self.drafts.get(name,(None,None))[1]
        if t is not None and t.text!=text:
            raise ValueError('此代号已有固定问法，换一种问法时请使用新代号')
        if name==self.active:
            return
        if t is None:
            x = key_vector(key)
            if not np.isfinite(raw):
                raise ValueError('无效的词义输入')
        if name in self.bank.locations:
            self.bank.wake(name)
        self._credit()
        if t is None:
            bias = 0. if self.mode in ('reset','fixed') else self.words.get(text,0.)
            score = float(np.clip(raw,-2.,2.)+bias)
            t = self.lesson_type(text,score,self._old(),self.usage,float(self.trust@RATES),self.mode=='fixed')
            if len(self.drafts)>=4:
                self.drafts.pop(next(iter(self.drafts)))
                self.rejected += 1
            self.drafts[name] = x,t
        self.active = name

    def response(self) -> np.ndarray:
        return self.bank.read() if self.committed else self.current.state.signed

    def priorities(self, values: np.ndarray, votes: np.ndarray) -> tuple:
        """Predictive entropy first, optional verification when the map is certain."""
        if self.current.state.risk<=.08:
            return self.gain(values,votes),'audit'
        return entropy(values),'learn'

    def gain(self, values: np.ndarray, votes: np.ndarray) -> np.ndarray:
        """Expected log gain over a two-sign mixture of random-address teachers."""
        p = .06+.88*values
        t = self.current
        w = np.exp(t.null-np.logaddexp(*t.null))[0]
        q = .5+.88*(2*w-1)*(votes.mean(1)-.5)
        return p*np.log(p/q)+(1.-p)*np.log((1.-p)/(1.-q))

    def ask(self, index: int, points: list[int], *, teach: bool) -> Request:
        if (self.active is None or self.pending is not None or type(index) is not int or
                not 0<=index<SIZE or type(teach) is not bool):
            raise ValueError('Invalid or pending query')
        if len(points)!=(12 if teach else 2):
            raise ValueError('Unexpected menu')
        pairs,votes = masks(self.delay.rows,points)
        values = (.5+.5*self.response()@(2.*votes.T-1.)).clip(0.,1.)
        j,reason = 0,'test'
        if teach:
            if self.done:
                raise ValueError('This lesson has stopped asking')
            scores,reason = self.priorities(values,votes)
            order = (index+np.arange(SIZE))%SIZE
            r,j = divmod(int(scores.round(10)[order].argmax()),len(pairs))
            index = int(order[r])
        answer = Request(index,tuple(map(int,pairs[j])),int(round(float(values[index,j]),10)>.5),teach,reason)
        self.pending = answer,votes[j].astype(bool)
        return answer

    def settle(self, correct: bool | None, *, skip: bool = False) -> None:
        if self.pending is None:
            raise ValueError('No pending query')
        d,votes = self.pending
        if skip and (not d.buy or correct is not None):
            raise ValueError('Cannot skip')
        if not skip and ((d.buy and type(correct) is not bool) or (not d.buy and correct is not None)):
            raise ValueError('Missing or unexpected verdict')
        if d.buy and not skip:
            t = self.current
            y = d.choice^int(not correct)
            trial,state,num,support = t.propose(d.index,votes,y)
            null = t.null+np.log([.5+.44*support,.5-.44*support])
            # The smaller of the two ratios controls a false admission for either fixed sign.
            ratio = t.log_ratio+num+t.null.max()-null.max()
            if self.committed:
                self.bank.write(state.signed)
            else:
                if ratio>=LIMIT:
                    self.bank.install(self.active,self.drafts[self.active][0],t,state.signed)
                    del self.drafts[self.active]
                    self.allocations += 1
                self.trial_path += float(np.linalg.norm(state.signed-t.state.signed))
                self.trial_steps += 1
            t.counts,t.state,t.null,t.log_ratio = trial,state,null,float(ratio)
            t.paid += 1
            self.paid += 1
        self.steps += 1
        self.pending = None

    def payload(self) -> dict:
        tasks = list(self.bank.stats.values())+[t for _,t in self.drafts.values()]
        fields = ('maps','counts','prior','null')
        return dict(keys=sum(b.keys.nbytes for b in self.bank.blocks),
                    draft_keys=sum(x.nbytes for x,_ in self.drafts.values()),
                    matrices=sum(b.matrix.nbytes for b in self.bank.blocks if b.matrix is not None),
                    dual=0 if self.bank.dual is None else self.bank.dual.nbytes,
                    statistics=sum(getattr(t,f).nbytes for t in tasks for f in fields),
                    responses=sum(t.state.address.nbytes+t.state.signed.nbytes+
                                  t.state.paths.nbytes for t in tasks),prior=self.trust.nbytes)



class Diagnostic(Student):
    """Price information about the rule and evidence for storing it, on the same receipt."""
    def priorities(self, values: np.ndarray, votes: np.ndarray) -> tuple:
        if self.committed or self.current.state.risk<=.08:
            return super().priorities(values,votes)
        return entropy(values)+.45*self.gain(values,votes),'joint'


class CoupledLesson(Lesson):
    """One latent per-skill reliability. Same initial row priors as the independent model."""
    def prior_moments(self, row: np.ndarray, f: np.ndarray, idx: np.ndarray) -> tuple:
        lift = .16+6.72*f
        flexible = .5*self.prior*lift.prod(2)
        exact = .5*self.prior*(8.*f).prod(2)
        coeff = flexible[:,:,None]/lift
        old = .16*row*coeff.sum(1)[:,:,None]
        for i in (0,1):
            np.add.at(old[i],(idx,self.maps),exact[i,:,None]+6.72*coeff[i]*f[i])
        return flexible+exact,old


class Coupled(Diagnostic):
    lesson_type = CoupledLesson
