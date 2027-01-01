"""E16 post-hoc paired controls. Each locally bound game runner uses the original play()."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from types import FunctionType
from typing import Callable

import numpy as np

from experiments import keel_play as arena
from mqr.studies.keel_agent import Coach, Delay, LanguageRow, Offer

PLAN = arena.ROOT/'analysis/keel_match_plan.md'
DEST = arena.ROOT/'analysis/results/keel_match.json'
HORIZON = 512
FIXED_QUOTA = ('even_f','front_f')
ACTIVE_QUOTA = ('even_a','even_small','front_a','adapt_a','front_prior','front_alone',
                'front_table','front_shared_switch')
FREE = ('fixed_table','fixed_prior','fixed_alone','address')
ARMS = FIXED_QUOTA + ACTIVE_QUOTA + FREE
MODES = {'fixed_table':'table','fixed_prior':'prior','fixed_alone':'alone',
         'front_prior':'prior','front_alone':'alone','front_table':'table',
         'front_shared_switch':'alone'}


class Matched(Coach):
    """Original coach with controlled width and purchase clock. No stage or teacher inputs."""
    def __init__(self, semantic: Callable[[str],LanguageRow], mode: str, phase: int, quota: int = 0):
        if mode not in ARMS:
            raise ValueError('Unknown control')
        if mode in ACTIVE_QUOTA+FIXED_QUOTA and not HORIZON//4 <= quota <= HORIZON:
            raise ValueError('Need one quarter or more for the matched protocol')
        super().__init__(semantic,MODES.get(mode,'fixed'),phase,quota)
        self.delay = Delay(2 if mode=='even_small' else 8)
        self.arm = mode
        self.clock = {}
        self.spare = quota-HORIZON//4

    def _key(self, item: tuple):
        return item[0] if self.arm=='front_shared_switch' else super()._key(item)

    def offer(self, text: str, signal: str, pair: tuple[int,int]) -> Offer:
        if self.moves>=HORIZON:
            raise ValueError('Full horizon already consumed')
        proposal = super().offer(text,signal,pair)
        i = self.moves
        if self.arm=='address':
            slot = self.clock.setdefault(text,(self.phase+len(self.clock))%4)
            self.clock[text] = (slot+1)%4
            uncertain = proposal.reason in ('unknown','split')
            buy = uncertain or slot==0
            why = proposal.reason if uncertain else ('audit' if buy else 'reuse')
        elif self.arm in FREE:
            return proposal
        elif self.arm.startswith('even'):
            offset = i*self.quota+128*self.phase
            buy = (offset+self.quota)//HORIZON > offset//HORIZON
            why = 'even' if buy else 'reuse'
        elif (i+self.phase)%4==0:
            buy,why = True,'audit'
        else:
            urgent = proposal.reason in ('unknown','split')
            # Count non-regular slots, including the current one.
            start = (i+self.phase)%4
            regular = (HORIZON-i+start-1)//4
            must = HORIZON-i-regular<=self.spare
            buy = self.spare>0 and (self.arm!='adapt_a' or urgent or must)
            self.spare -= int(buy)
            why = ('early' if self.arm!='adapt_a' else 'uncertain' if urgent else 'fill') if buy else 'reuse'
        pending = self.pending
        if pending[4]!=proposal.buy or len(pending)!=7:
            raise AssertionError('Changed original offer protocol')
        self.pending = (*pending[:4],buy,*pending[5:])
        return replace(proposal,buy=buy,reason=why)


# Use the identical game code with one class binding replaced in a private namespace.
# No mutable patch in the shared arena module or any other test process.
play = FunctionType(arena.play.__code__,{**arena.play.__globals__,'Coach':Matched},
                    'matched_play',arena.play.__defaults__)


def reduce_record(r: dict) -> dict:
    out = dict(correct=[sum(t['correct'] for t in s) for s in r['stages']],
               paid=[sum(t['asked'] for t in s) for s in r['stages']],
               held=[float(np.mean(h[0])) for h in r['hold']],
               old=[float(np.mean(h)) for h in r['old']],
               schedule=[int(''.join(t['paid'] for t in s),2) for s in r['stages']])
    if sum(out['paid'])!=r['ledger'] or len(r['games'])!=16:
        raise ArithmeticError('Unsettled game or budget')
    return dict(**out,**{k:r[k] for k in ('trace','ledger','protected','reason','switches',
                                            'expansion','steps','language_rows','width')})


def run(args: tuple) -> tuple:
    seed,domain,baseline = args
    lang,panel = arena.language(),arena.questions(seed)
    rows = {}
    for key in ('fixed','active'):
        rows[key] = reduce_record(arena.play(seed,domain,key,lang,panel))
        if rows[key]!=baseline[key]:
            raise ArithmeticError('Original trajectories do not replay')
    for mode in ARMS:
        quota = rows['fixed' if mode in FIXED_QUOTA else 'active']['ledger'] if mode not in FREE else 0
        r = reduce_record(play(seed,domain,mode,lang,panel,quota))
        if mode!='even_small' and (r['width']!=8*HORIZON or r['expansion']):
            raise ArithmeticError('Budget control received unmatched memory')
        if quota and r['ledger']!=quota:
            raise ArithmeticError('Per-user count mismatch')
        if mode.startswith('front_') and mode not in ('front_f','front_a'):
            if rows['front_a']['schedule']!=r['schedule']:
                raise ArithmeticError('Different teaching positions')
        rows[mode] = r
    return seed,domain,rows


def summarize(results: dict) -> dict:
    boot = np.random.default_rng(17434).integers(32,size=(10000,32))
    def ci(x):
        return [float(x.mean()),*np.percentile(x[boot].mean(1),[2.5,97.5]).tolist()]
    panels = {}
    for domain,users in results.items():
        data = {}
        for mode in ('fixed','active')+ARMS:
            rows = [users[s][mode] for s in arena.SEEDS]
            def field(k):
                return np.array([r[k] for r in rows])
            accuracy = field('correct')/64
            data[mode] = dict(hit=accuracy.mean(1),paid=field('ledger'),before=accuracy[:,:5].mean(1),
                              shift=accuracy[:,5],returning=accuracy[:,7],
                              novel=field('held')[:,3],new_final=field('held')[:,-1],
                              old=field('old')[:,-1],change=field('switches'),
                              extra=field('expansion'),width=field('width')/512)
        means = {m:{k:float(x.mean()) for k,x in d.items()} for m,d in data.items()}
        diffs = {}
        for a,b in [('fixed','even_f'),('fixed','front_f'),('active','even_a'),('active','front_a'),
                    ('active','even_small'),('active','adapt_a'),('even_a','even_small'),
                    ('adapt_a','front_a'),('fixed','address'),('fixed','fixed_table'),
                    ('fixed','fixed_prior'),('fixed_prior','fixed_alone'),('front_a','front_prior'),
                    ('front_a','front_table'),('front_prior','front_table'),
                    ('front_prior','front_alone'),('front_prior','front_shared_switch'),
                    ('front_shared_switch','front_alone')]:
            diffs[a+'-'+b] = {k:ci(v-data[b][k]) for k,v in data[a].items()}
        panels[domain] = dict(means=means,diffs=diffs)
    return panels


def main() -> None:
    source = arena.DEST.read_bytes()
    doc = json.loads(source)
    if doc['plan']!=sha256(arena.PLAN.read_bytes()).hexdigest() or doc['language']!=sha256(arena.CACHE.read_bytes()).hexdigest():
        raise ValueError('Source mismatch')
    jobs = [(seed,domain,{k:reduce_record(doc['results'][domain][str(seed)][k]) for k in ('fixed','active')})
            for domain in arena.DOMAINS for seed in arena.SEEDS]
    results = {d:{} for d in arena.DOMAINS}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for seed,domain,rows in pool.map(run,jobs):
            results[domain][seed] = rows
    out = dict(source=sha256(source).hexdigest(),plan=sha256(PLAN.read_bytes()).hexdigest(),
               summary=summarize(results),rows=results)
    DEST.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')
    for d,p in out['summary'].items():
        for m,s in p['means'].items():
            print(d,m,*(round(s[k],4) for k in ('hit','paid','before','shift','novel','old')))


if __name__=='__main__':
    main()
