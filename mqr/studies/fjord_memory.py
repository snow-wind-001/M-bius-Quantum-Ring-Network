"""Exact interruption, bounded replay-free standby and gated retirement of finished tasks."""
from __future__ import annotations

from copy import copy
import json

import numpy as np

from mqr.studies.estuary_agent import Delay, Request, masks
from mqr.studies.fjord_agent import Diagnostic, Separate

BALLOTS = (np.arange(256)[:,None] >> np.arange(8)) & 1


def policy(response: np.ndarray) -> bytes:
    """Eight rows of actions for every eight-bit near/far ballot."""
    score = (.5+.5*response@(2.*BALLOTS.T-1.)).round(10)
    return np.packbits(score>.5,bitorder='little').tobytes()


def summary_bytes(obj: object) -> bytes:
    return json.dumps(obj,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()


def pack_lesson(key: np.ndarray, t, prior: bytes) -> bytes:
    """FP64 key, priors frozen before learning, counters and both running null scores."""
    head = summary_bytes([t.text,t.raw,t.share,t.fixed,t.paid,t.counts.tolist(),
                          t.null.tolist(),t.log_ratio])
    return key.astype('<f8').tobytes()+head+b'\n'+prior


def restore(record: bytes, lesson_type) -> tuple:
    """Recover a trial without access to a single later payment or revised source."""
    key = np.frombuffer(record[:512],dtype='<f8').copy()
    head,prior = record[512:].split(b'\n',1)
    text,raw,share,fixed,paid,counts,null,ratio = json.loads(head)
    refs = json.loads(prior)
    src = [(w,np.array(x,dtype=np.uint8)) for w,x,_ in refs]
    usage = {w:u for w,_,u in refs}
    t = lesson_type(text,raw,src,usage,share,fixed)
    t.paid,t.counts,t.log_ratio,t.null = paid,np.array(counts,dtype=np.int64),ratio,np.array(null)
    t.state = t.infer(t.counts,paid)
    return key,t,prior


class Continuity:
    """Mixin over a diagnostic student. Keep one live draft, and bounded inactive summaries."""
    def __init__(self, *args, budget: int = 16384, priority: bool = True,
                 retire: bool = True, **kwargs):
        if budget<0:
            raise ValueError('Negative standby budget')
        self.budget,self.priority,self.retire = budget,priority,retire
        self.standby,self.strength,self.frozen = {},{},{}
        self.prior_bytes = b''
        self.epoch = self.resumed = self.peak = self.verified = self.denied = self.offers = 0
        self.released = self.packed = self.evictions = self.peak_drafts = 0
        super().__init__(*args,**kwargs)

    def _old(self) -> list:
        sources = super()._old()
        self.prior_bytes = summary_bytes([[w,x.tolist(),self.usage.get(w,0.)] for w,x in sources])
        return sources

    def size(self) -> int:
        return sum(len(v)+8+len(k.encode()) for k,v in self.standby.items())

    def encode(self, record: bytes) -> bytes:
        return record

    def decode(self, record: bytes) -> bytes:
        return record

    def _sleep(self, name: str) -> None:
        x,t = self.drafts[name]
        rec = pack_lesson(x,t,self.prior_bytes)
        compressed = self.encode(rec)
        if self.decode(compressed)!=rec:
            raise ArithmeticError('Standby packet did not round-trip')
        key,candidate,_ = restore(rec,self.lesson_type)
        if (not np.array_equal(key,x) or not np.array_equal(t.state.signed,candidate.state.signed)
                or not np.array_equal(t.state.address,candidate.state.address)
                or not np.array_equal(t.state.paths,candidate.state.paths)
                or not np.array_equal(t.prior,candidate.prior)
                or not np.array_equal(t.maps,candidate.maps)):
            raise ArithmeticError('Unfaithful compressed draft')
        self.standby[name] = compressed
        self.strength[name] = t.log_ratio
        self.packed += 1
        del self.drafts[name]
        self.prior_bytes = b''
        while self.size()>self.budget:
            w = min(self.strength,key=self.strength.get) if self.priority else next(iter(self.standby))
            self.standby.pop(w)
            self.strength.pop(w)
            self.evictions += 1
            self.rejected += 1
        self.peak = max(self.peak,self.size())

    def activate(self, name: str, key: np.ndarray, text: str, raw: float) -> None:
        if self.pending is not None:
            raise ValueError('Pending decision')
        if self.active==name:
            return super().activate(name,key,text,raw)
        packet = self.standby.get(name)
        if packet is not None:
            x,t,prior = restore(self.decode(packet),self.lesson_type)
            if t.text!=text:
                raise ValueError('暂停的课程需要使用首次问法')
            self.drafts[name] = x,t
            del self.standby[name],self.strength[name]
        elif name not in self.bank.stats:
            if not isinstance(name,str) or not name.strip() or not isinstance(text,str) or not text.strip():
                raise ValueError('Missing name or sentence')
            if not np.isfinite(raw) or np.shape(key)!=(64,) or not np.isfinite(np.linalg.norm(key)) or np.linalg.norm(key)<1.e-10:
                raise ValueError('Invalid key or sentence prior')
        elif self.bank.stats[name].text!=text:
            raise ValueError('保留的课程需要使用首次问法')
        if self.active in self.drafts:
            self._sleep(self.active)
        if packet is not None:
            self.prior_bytes = prior
            self.resumed += 1
        super().activate(name,key,text,raw)
        if self.retire and len(self.sealed)//8>self.epoch:
            self.release()
            self.epoch = len(self.sealed)//8
        if name in self.frozen and (not self.done or policy(self.response())!=self.frozen[name]):
            raise ArithmeticError('Policy drift')
        # Switching kernels in a live board must not reset its chronological state.
        self.delay.fifo = self.fifo or name in self.frozen
        self.peak_drafts = max(self.peak_drafts,self.draft_size())

    def settle(self, correct: bool | None, *, skip: bool = False) -> None:
        super().settle(correct,skip=skip)
        if self.committed:
            self.prior_bytes = b''

    def clear_board(self) -> None:
        super().clear_board()
        if self.active in self.frozen:
            self.delay = Delay(8,True)

    def ask(self, index: int, points: list[int], *, teach: bool) -> Request:
        if self.active not in self.frozen:
            return super().ask(index,points,teach=teach)
        if (type(teach) is not bool or teach or self.pending or len(points)!=2
                or type(index) is not int or not 0<=index<8 or not self.done):
            raise ValueError('Frozen primary lesson')
        _,votes = masks(self.delay.rows,points)
        c = int(np.packbits(votes.astype(bool),bitorder='little')[0])
        answer = (self.frozen[self.active][index*32+c//8]>>(c%8))&1
        q = Request(index,tuple(points),answer,False,'test')
        self.pending = q,votes[0].astype(bool)
        self.offers += 1
        return q

    def release(self) -> None:
        """Commit a small frozen action table only after checking all possible ballots."""
        if self.pending is not None:
            raise ValueError('Pending decision')
        b = self.bank
        for block in b.blocks:
            w = block.matrix
            if w is None:
                w,_ = b._fit(block.keys,b.references(block.names))
            for key,name in zip(block.keys,block.names,strict=True):
                if name in self.frozen or name not in self.sealed or self.active==name:
                    continue
                t = b.stats[name]
                saved = t.maps.nbytes+t.state.paths.nbytes+t.prior.nbytes-256-8
                if saved<=0 or t.state.risk>.08:
                    continue
                reference = (w@key).reshape(8,8)
                actions = policy(t.state.signed)
                if np.max(abs(reference-t.state.signed))>1.e-8 or policy(reference)!=actions:
                    self.denied += 1
                    continue
                v,vstate = copy(t),copy(t.state)
                v.maps,v.prior,v.source = np.empty((0,8),dtype=np.uint8),np.empty(0),[]
                # Source ranking needs the total mass even after per-path arrays are retired.
                v.source = [()]
                vstate.paths = np.array([t.state.paths.sum()])
                v.state = vstate
                b.stats[name],self.frozen[name] = v,actions
                self.verified += 2048
                self.released += saved

    def draft_size(self) -> int:
        return self.size()+len(self.prior_bytes)+sum(k.nbytes+t.maps.nbytes+t.prior.nbytes+
                t.counts.nbytes+t.null.nbytes+t.state.address.nbytes+t.state.signed.nbytes+
                t.state.paths.nbytes for k,t in self.drafts.values())

    def payload(self) -> dict:
        return dict(super().payload(),paused=self.size(),source_bytes=len(self.prior_bytes),
                    policies=sum(map(len,self.frozen.values())))





class Learner(Continuity,Separate):
    """Only challenge an old explanation once it has accrued substantial evidence."""
    def priorities(self, values: np.ndarray, votes: np.ndarray) -> tuple:
        t = self.current
        if t.paid<6 or t.state.paths.sum()<.35:
            return Diagnostic.priorities(self,values,votes)
        return super().priorities(values,votes)
