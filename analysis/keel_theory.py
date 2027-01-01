"""Exact CPU checks for the E16 hidden-change audit and its statistical limits."""
from __future__ import annotations

from dataclasses import asdict
from fractions import Fraction
from itertools import product
import json
from math import comb
from pathlib import Path

from mqr.studies.keel_theory import Reserve, SignAudit, plan

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'analysis/results'


def grid(period: int, purchases: int, phase: int) -> tuple[int, ...]:
    """One balanced period. Uniform integer phase realizes the ideal coverage."""
    if not 0 <= phase < period or not 0 <= purchases <= period:
        raise ValueError('Invalid cyclic quota')
    return tuple(((t+1)*purchases+phase)//period - (t*purchases+phase)//period
                 for t in range(period))


def cyclic(mask: tuple[int, ...], width: int) -> tuple[int, int]:
    """Count starts with a purchase and summed delayed errors, including purchased turn."""
    period = len(mask)
    hits = errors = 0
    for start in range(period):
        for offset in range(width):
            errors += 1
            if mask[(start+offset) % period]:
                hits += 1
                break
    return hits, errors


def verify_grids(limit: int = 10) -> dict:
    """Exhaust all deterministic schedules and verify tight bounds for each quota."""
    masks = masks_widths = frontier = 0
    for n in range(1, limit+1):
        for bits in product((0,1), repeat=n):
            masks += 1
            p = sum(bits)
            for width in range(1,n+1):
                cover, errors = cyclic(bits, width)
                if cover > min(n,width*p) or errors < sum(max(0,n-j*p) for j in range(width)):
                    raise AssertionError('Lower bound violation')
                masks_widths += 1
        for p in range(n+1):
            for width in range(1,n+1):
                theory = min(n,width*p), sum(max(0,n-j*p) for j in range(width))
                for phase in range(n):
                    if cyclic(grid(n,p,phase), width) != theory:
                        raise AssertionError('Phase grid missed a tight bound')
                    frontier += 1
    return dict(max_period=limit, masks=masks, mask_width_pairs=masks_widths,
                tight_grid_checks=frontier)


def false_alarm_probability(n: int, width: int, error: Fraction) -> Fraction:
    """Exact absorbing probability for overlapping majority windows in n iid votes."""
    live = {(): Fraction(1)}
    for _ in range(n):
        updated = {}
        for old, mass in live.items():
            for mistake, prob in ((0,1-error),(1,error)):
                new = old+(mistake,)
                if len(new)==width and sum(new)>width//2:
                    continue
                state = new[1:] if len(new)==width else new
                updated[state] = updated.get(state,Fraction(0))+mass*prob
        live = updated
    return 1-sum(live.values(),Fraction(0))


def best_error(n: int, error: Fraction) -> Fraction:
    """Equal-prior Bayes error by full tape enumeration, including ties."""
    total = Fraction(0)
    for bits in product((0,1),repeat=n):
        k = sum(bits)
        total += min(error**k*(1-error)**(n-k), error**(n-k)*(1-error)**k)
    return total/2


def verify_bayes(error: Fraction, limit: int) -> list:
    rows = []
    for n in range(limit+1):
        exact = best_error(n,error)
        tail = sum(comb(n,k)*error**k*(1-error)**(n-k)
                   for k in range(n//2+1,n+1))
        if n%2 == 0:
            tail += comb(n,n//2)*error**(n//2)*(1-error)**(n//2)/2
        if tail != exact:
            raise AssertionError('Two-world testing calculation failed')
        rows.append(float(exact))
    return rows


def clean_demo(span: int) -> dict:
    """One persistent reversal and a burst started just after the first paid turn."""
    delays, attacks = [], []
    for phase in range(span):
        audit = SignAudit(Reserve(span,1),phase)
        mistakes = 0
        for _ in range(span):
            side,buy = audit.offer(True)
            mistakes += int(side==1)
            if buy:
                audit.settle(side==-1)
        if audit.paid != 1 or audit.side!=-1:
            raise AssertionError('Persistent reversal was missed')
        delays.append(mistakes)
        # An observer of past purchases attacks only immediately after a buy.
        audit = SignAudit(Reserve(span,1),phase)
        while True:
            side, buy = audit.offer(True)
            if buy:
                audit.settle(True)
                break
        wrong = 0
        for _ in range(span-1):
            side,buy = audit.offer(True)
            if buy:
                raise AssertionError('Unexpected purchase')
            wrong += int(side==1)
        attacks.append(wrong)
    return dict(span=span,persistent_errors=delays,mean=sum(delays)/span,
                adaptive_burst_errors=attacks,
                fixed_burst_hit=[min(1,k/span) for k in range(1,span+1)])


def previous_proxy() -> dict:
    """Compare recovered action evidence to the latent program only for source diagnosis."""
    rows = json.loads((RESULTS/'jetty_online.json').read_text())['runs']['live']['rows']
    counts = []
    for i in range(len(rows[0]['target'])):
        mistakes = valid = 0
        for row in rows:
            evidence = row['evidence'][i]
            if not evidence:
                continue
            if evidence!=(2*row['pick'][i]-1)*(2*row['bit'][i]-1):
                raise AssertionError('Unrecognized verdict')
            valid += 1
            mistakes += int((evidence>0) != bool(row['target'][i]))
        counts.append((mistakes,valid))
    return dict(students=len(counts),paid=len(counts)*len(rows),
                informative=sum(n for _,n in counts),mismatch=sum(m for m,_ in counts),
                worst_student=max(m/n for m,n in counts),zero_students=sum(m==0 for m,_ in counts))


def run() -> dict:
    one = Fraction(1,20)
    reserve = plan(128,20,float(one),.05,.01)
    if reserve is None:
        raise AssertionError('Expected a feasible example')
    max_paid = reserve.cap(128)
    false_alarm, miss = reserve.bounds(128,float(one))
    iid_exact = false_alarm_probability(max_paid,reserve.window,one)
    if float(iid_exact)>false_alarm:
        raise AssertionError('Union bound failed')
    return dict(exhaustive=verify_grids(), clean=clean_demo(4), proxy=previous_proxy(),
                example=dict(horizon=128, error=float(one), alpha=.05, beta=.01,
                             **asdict(reserve), max_paid=max_paid, stable_bound=false_alarm,
                             stable_iid=float(iid_exact), missed_bound=miss,
                             shared_error_miss=float(one), iid_bayes=verify_bayes(one,10)))


if __name__=='__main__':
    data = json.dumps(run(),ensure_ascii=False,indent=2,allow_nan=False)
    (RESULTS/'keel_theory.json').write_text(data+'\n')
    print(data)
