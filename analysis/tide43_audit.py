"""E43. Independent Go replay, ordinary tables, sampled CPU reconstructions and crossed intervals."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from analysis import crossing42_audit as prior
from analysis.strait41_audit import GoBoard, L, R, TIMES, canonical, check, decisions, menu, replay
from analysis.strait41_alias_audit import DATA, curriculum, estimates
from mqr.studies.crossing42_shape import enrich
from mqr.studies.strait41_space import Spatial
from mqr.studies.strait41_tape import Tape

ARMS = ('bank', 'solo', 'vote')
SEEDS = tuple(range(43101, 43119))
DIR = DATA / 'tide43_games'
OUT = DATA / 'tide43_audit.json'
PANEL = DATA / 'tide43_online.json'
SPACE = DATA / 'tide43_exam.json'
FIT = DATA / 'crossing42_fit_more.json'
MAPS = DATA / 'tide43_score.npz'
digest = prior.digest


def prepare() -> tuple:
    """Reconstruct both exam sets and integer signs, then check the archived test counts."""
    identity = json.loads(MAPS.with_suffix('.json').read_bytes())['sources']
    for path in (FIT, PANEL, SPACE, MAPS):
        check(digest(path) == identity[path.name], 'mismatched '+path.name)
    data = json.loads(PANEL.read_bytes())
    rows = data['panels']
    starts, boards, _ = replay(rows, range(8640, 8760))
    other = json.loads(SPACE.read_bytes())
    first, states, _ = replay(other['panels'], range(8400, 8520))
    check(not (starts | boards) & (first | states), 'overlap between exams')
    pts = np.array([r['points'] for r in rows])
    labels = np.array([r['ownership'] for r in rows])
    truths = {}
    for sign in (1, -1):
        truth, _, tied = decisions(sign * labels, pts, True)
        truths[sign] = truth.reshape(9, -1)
    check(np.array_equal(tied.reshape(9, -1), truths[1] == truths[-1]), 'tie or sign reversal')
    tie = (pts[:, R] < pts[:, L]).ravel()
    with np.load(MAPS, allow_pickle=False) as z:
        fields = z['online_more_scores']
        answers = decisions(fields, pts, False)[0]
        counts = (answers.reshape(9, -1)==truths[1]).reshape(9, 120, 360).sum(2)
        np.testing.assert_array_equal(counts, z['online_more_correct'])
    slopes = {}
    for axis in (0, 1):
        for cue in range(3):
            x = estimates(fields, pts, axis, cue)
            slopes[axis, cue] = (x[:, R] - x[:, L]).reshape(-1, 3)
    return (truths, tie, slopes), starts | boards | first | states, data['inputs'], int(tied.sum())


def validate_sources(keys: dict, panel: dict) -> None:
    """Verify log dependencies and classroom/exam engine identities locally."""
    needed = {'engine', 'weights', 'experiments/tide43_run.py', 'experiments/crossing42_predict.py',
              'analysis/results/crossing42_fit_more.json', 'analysis/tide43_plan.md',
              'mqr/studies/tide43_student.py', 'analysis/results/berth_text.json'}
    needed.update(('mqr/studies/crossing42_compact.py', 'mqr/studies/crossing42_shape.py',
                   'experiments/crossing42_run.py', 'mqr/studies/crossing42_student.py'))
    check(needed <= keys.keys(), 'incomplete input manifest')
    for name, value in keys.items():
        if name in ('engine', 'weights'):
            check(value == panel[name], 'different teacher')
        else:
            path = DATA.parents[1] / name if '/' in name else DATA / name
            check(digest(path) == value, 'changed dependency '+name)


class Frozen(prior.Frozen):
    """Use the independent E42 orientation handling with the two enlarged E42 fits."""

    def __init__(self):
        current = json.loads(FIT.read_bytes())
        check(current['mode']=='more', 'wrong model')
        self.models = []
        for seed in ('4101', '4102'):
            path = Path.home() / '.cache' / 'mqr-crossing42' / f'more_{seed}.pt'
            net = Spatial()
            state = torch.load(path, map_location='cpu', weights_only=True)
            signature = sha256()
            for key, value in sorted(state.items()):
                signature.update(key.encode())
                signature.update(value.numpy().tobytes())
            check(signature.hexdigest()==current['models'][seed]['final'], 'checkpoint mismatch')
            net.load_state_dict(state)
            self.models.append(net.eval())


def sample(seed: int, number: int, policy: str, k: int) -> bool:
    """Exactly one preselected prefix in each half-game, across all three policies."""
    return k%4 == (seed+number+ARMS.index(policy))%4


class Clerk(prior.Clerk):
    """Independent uncompressed table, charging the compact implementation for storage."""

    def memory(self) -> int:
        return 384*((len(self.archives)+5)//6)


class VoteClerk(prior.Clerk):
    """Rebuild count scores from all current cards without following the learner state."""

    def begin(self, index: int) -> None:
        self.key = self.tasks[index][1]
        self.names.setdefault(self.key, np.zeros(3, int))
        self.cards, self.plasticity = [], []
        self.correct = []
        self.trace = [self.maximum()]
        self.verify()

    def maximum(self) -> np.ndarray:
        counts = self.names[self.key] + sum(self.correct, np.zeros((2,3), int))
        leaders = np.broadcast_to(counts, (2,3)) == counts.max()
        return leaders/leaders.sum()

    def recall(self, index: int) -> tuple:
        post = self.archives[index][0]
        v = post[0]-post[1]
        return v, v, v, 0.

    def verify(self) -> None:
        self.peak = max(self.peak, self.memory()+8*(12+3*len(self.cards)))
        for i, (_, line, margin) in enumerate(self.archives):
            if margin>0.:
                check(abs(self.recall(i)[0]@line-margin)<1.e-10, 'vote readout changed')
                self.counts['checks'] += 1

    def tally(self, row: np.ndarray, tie_ok: bool, change: list) -> None:
        """Row already points toward the preferred answer. Infer tie correctness explicitly."""
        scores = np.stack((row,-row))
        self.correct.append(np.where(abs(scores)<=1.e-12, tie_ok, scores>0.))
        updated = self.maximum()
        step = float(np.linalg.norm(updated-self.trace[-1]))
        np.testing.assert_allclose(change, [step,1.,0], atol=1.e-10, rtol=0.)
        self.trace.append(updated)
        self.cards.append(row)
        self.plasticity.append(step)
        self.counts['nonzero'] += int(step>1.e-12)
        self.verify()

    def seal(self, record: dict) -> None:
        self.names[self.key] += np.sum(self.correct, axis=0).max(0)
        super().seal(record)


def game(seed: int, clerk: Clerk, index: int, style: int, review: bool, offset: int,
         logs: list, exam: set, model: Frozen, cache: dict, checked: set) -> None:
    """Recover actions before reading any answers. Check two CNN forecasts per game."""
    number = clerk.counts['games']
    row = logs[number]
    history = row['history']
    check(index==row['idx'] and style==row['style'] and row['review'] is review
          and len(row['events'])==8 and 48<len(history)<425 and history[-2:]==[100,100], 'game')
    target, _, axis, cue, _ = clerk.tasks[index]
    original = (number, style, tuple(history))
    opening = random.Random(330000000+100*(20000000+seed)+number)
    r = random.Random(420010000+seed*100+number)
    b, visits = GoBoard(10), [0]*100
    tape = Tape(direct=True)
    for depth, move in enumerate(history):
        if 8<=depth<=48 and depth%4==0:
            check(canonical(b) not in exam, 'overlap with evaluation')
        if depth not in TIMES:
            if original not in checked:
                expected = menu(b, opening, 1)[0] if depth<8 else prior.fill(b, style, r, visits)
                check(move==expected, 'continuation mismatch')
            if depth<48:
                tape.play(b, move)
            else:
                b.play(move)
            continue
        k = TIMES.index(depth)
        event = row['events'][k]
        points = menu(b, random.Random(421100000+seed*1000+number*10+k), 16)
        x = np.asarray(event['x'], dtype=float)
        check(x.shape==(16,3) and np.isfinite(x).all() and abs(x).max() <= 2.+1.e-12,
              'nonfinite or invalid menu')
        if sample(seed, number, clerk.mode, k):
            prefix = tuple(b.move_history)
            if prefix not in cache:
                cache[prefix] = model.maps(enrich(tape.read()))
            expected = estimates(cache[prefix][None], [points], axis, cue)[0]
            np.testing.assert_allclose(x, expected, rtol=0., atol=1.e-12)
            clerk.counts['sampled'] += 1
        p = clerk.trace[-1]
        policy = 'review' if review else clerk.mode
        j, buy, info = prior.choose(x, p, policy, k+offset, len(clerk.cards))
        weights = clerk.recall(index)[0] if review else p[0]-p[1]
        a, c = int(L[j]), int(R[j])
        delta = x[c]-x[a]
        value = float(weights@delta)
        action = int(value>1.e-12 or (abs(value)<=1.e-12 and points[c]<points[a]))
        check(points==event['points'] and event['buy'] is buy and [a,c]==event['ij']
              and event['act']==action and abs(event['gain']-info)<1.e-9
              and move==points[(a,c)[action]], 'decision or buy before label')
        tape.play(b, move)
        clerk.counts['actions'] += 1
        receipt = review or buy
        calls = int(receipt)*(1+int(target>=3))
        times = event['ns']
        check(event['calls']==calls and (event['change'] is not None)==buy
              and 0<event['field_ns']<=times[0] and (times[1]>0)==receipt
              and (times[2]>0)==buy and min(times)>=0, 'billing')
        if not receipt:
            check(event['bit'] is None, 'unpaid answer')
            continue
        bit = event['bit']
        check(type(bit) is int and bit in (0,1), 'unknown answer')
        name = 'review' if review else 'teaching'
        clerk.counts[name] += 1
        clerk.counts[name+'_correct'] += int(action==bit)
        clerk.counts[name+'_calls'] += calls
        if buy:
            if not clerk.cards:
                check(offset+k==0 and value==0., 'first purchase')
                clerk.counts['first_paid'] += 1
                clerk.counts['first_correct'] += int(action==bit)
            signed = (2*bit-1)*delta
            if isinstance(clerk, VoteClerk):
                clerk.tally(signed, bit==int(points[c]<points[a]), event['change'])
            else:
                clerk.update(signed, event['change'])
    check(b.game_over, 'no terminal board')
    checked.add(original)
    clerk.counts['games'] += 1
    clerk.counts['moves'] += len(history)


def ledger(seed: int, mode: str, log: dict, tasks: list, exam: set, model: Frozen, cache: dict,
           checked: set) -> prior.Clerk:
    rng = random.Random(f'stream42/{seed}')
    clerk = VoteClerk(mode, tasks) if mode=='vote' else Clerk(mode, tasks)
    clerk.counts['sampled'] = 0
    check(len(log['games'])==21 and len(log['lessons'])==9, 'course count')
    for i in range(9):
        clerk.begin(i)
        for j, style in enumerate(rng.sample(range(3), 2)):
            game(seed, clerk, i, style, False, j*8, log['games'], exam, model, cache, checked)
        clerk.seal(log['lessons'][i])
        if i%3==2:
            game(seed, clerk, i//3, rng.randrange(3), True, 0, log['games'], exam, model, cache, checked)
    clerk.inspect(log)
    check(clerk.counts['sampled']==42, 'incomplete predicted menu sample')
    return clerk


def unique(p: np.ndarray, i: int) -> int:
    """A correct identification must have only one maximum."""
    return int(i==p.argmax() and (abs(p-p.max())<1.e-10).sum()==1)


def mark(clerk: prior.Clerk, cases: tuple) -> tuple:
    """Full trajectory counts by opening, plus independently computed ideal and recall checks."""
    truth, tie, slopes = cases
    rows = []
    hits = np.zeros((9, 17, 120), dtype=np.uint16)
    old_hits = np.zeros((9, 9, 120), dtype=np.uint16)
    for k, (target, _, axis, cue, sign) in enumerate(clerk.tasks):
        post, length = clerk.posts[k]
        coords = divmod(target, 3)
        hidden, public = coords[axis], coords[1-axis]
        side = int(sign==-1)
        y = truth[sign][target]
        delta = slopes[axis, cue]
        closed = np.array([table[k] for table in clerk.readouts[k:]])
        signed = post[:, 0]-post[:, 1]
        check(np.max(np.abs(signed[0]))==0., 'nonzero prior')
        weights = np.vstack((signed, sign*np.eye(3)[hidden], closed.reshape(-1,3)))
        scores = weights @ delta.T
        choices = np.where(abs(scores)<=1.e-12, tie, scores>0)
        counts = (choices==y).reshape(len(scores),120,360).sum(-1)
        n = len(post)
        hits[k,:n] = counts[:n]
        hits[k,n:] = counts[n-1]
        old_hits[k:,k] = counts[n+1::3]
        totals = counts.sum(1)
        trace = totals[:n].tolist()
        old, half, frozen = totals[n+1:].reshape(-1,3).T.tolist()
        check(trace[-1]==old[0]==half[0] and min(frozen)==max(frozen)==trace[-1],
              'wrong baseline for retention')
        first = next((i for i, v in enumerate(trace) if v>=34560), 17)
        held = trace[-1]>=34560
        stable = max((i+1 for i,v in enumerate(trace) if v<34560),default=0) if held else 17
        m, s = post[-1].sum(0), post[-1].sum(1)
        tied = int((m.max()-m<=1.e-10).sum()>1 or (s.max()-s<=1.e-10).sum()>1)
        rows.append(dict(index=k, tied=tied, task=target, hidden_axis=axis, sign=sign, cue=int(cue==public),
                         start=trace[0], first_hit=trace[1], correct=trace[-1], given=int(totals[n]),
                         n80=first, stable=stable, passed=int(held),
                         paid=n-1, length=length, trace=trace, old=old, half=half,
                         drop=old[0]-min(old), half_drop=half[0]-min(half),
                         first_side=unique(post[1].sum(1),side), side=unique(s,side),
                         meaning=unique(m,hidden), both=unique(m,hidden)*unique(s,side),
                         joint=unique(post[-1],3*side+hidden),
                         meaning_mass=float(m[hidden]), prior_mass=float(post[0,:,hidden].sum())))
    return rows, hits, old_hits


def subject(seed: int, actors: dict, net: Frozen, cases: tuple, exam: set) -> tuple:
    """Enforce identical early trajectories before prior transfer and count every later action."""
    check(set(actors)==set(ARMS), 'arm set')
    for a, b in zip(actors['bank']['games'][:6], actors['solo']['games'][:6], strict=True):
        check(a['history']==b['history'], 'first six trajectories')
        for x, y in zip(a['events'], b['events'], strict=True):
            check(all(x[k]==y[k] for k in ('points','x','ij','act','buy','bit')), 'first actions')
    rng = random.Random(f'side42/{seed}')
    tasks = [(*row, rng.choice((1,-1))) for row in curriculum(seed)]
    check(len({a[0] for a in tasks})==9 and len({a[1] for a in tasks[:3]})==3, 'course schedule')
    cache, checked = {}, set()
    result, arrays = {}, {}
    for mode in ARMS:
        clerk = ledger(seed, mode, actors[mode], tasks, exam, net, cache, checked)
        rows, new, old = mark(clerk, cases)
        result[mode] = dict(rows=rows, events=clerk.counts, minimum=clerk.lowest,
                            peak=clerk.peak, end=clerk.memory())
        arrays[mode] = dict(hits=new, old=old, paid=np.array([r['paid'] for r in rows]))
    check(all(a['trace']==b['trace'] for a,b in
              zip(result['bank']['rows'][:3],result['solo']['rows'][:3],strict=True)),
          'first course prefixes')
    return dict(arms=result, menus=len(cache), unique_games=len(checked)), arrays


def array_digest(x: np.ndarray) -> str:
    return sha256(np.asarray(x, dtype='<u2').tobytes()).hexdigest()


def draws(arrays: dict) -> dict:
    """Independently re-pool per-opening results before testing the 80% crossing."""
    rng = np.random.default_rng(380013)
    def schedule(n):
        return np.vstack((np.ones(n),rng.multinomial(n,np.full(n,1./n),2500)))
    students, openings = schedule(len(SEEDS)), schedule(120)
    out = {}
    for mode, row in arrays.items():
        current = row['hits'][:,:,:9].astype(float)
        past = row['old'].astype(float)
        data = []
        for i in range(0, len(students), 100):
            people = students[i:i+100].astype(np.int64)
            boards = openings[i:i+100]
            # Integer-valued products stay below 43,201, exact in binary64.
            counts = (current @ boards.T).transpose(3,0,1,2).astype(np.int64)
            tests = counts>=34560
            check(not tests[...,0].any(), 'expected uniformly low starts')
            first = np.where(tests.any(-1), tests.argmax(-1), 17)
            # There can be at most eight purchases. A final failure is always penalized by 17.
            stable = np.where(tests[...,8], 9-tests[...,::-1].argmin(-1), 17)
            latest = counts[...,8]
            delayed = (past @ boards.T).transpose(3,0,1,2).astype(np.int64)
            drop = np.stack([counts[:,:,j,8] - delayed[:,:,j:,j].min(-1)
                             for j in range(8)],axis=2)
            def pooled(x):
                return np.sum(x*people[:,:,None],axis=1)
            data.append(dict(stable=pooled(stable), n80=pooled(first), end=pooled(latest),
                             held=pooled(tests[...,8]), gain=pooled(latest-counts[...,0]),
                             worst=pooled(drop), cost=people@row['paid']))
        out[mode] = {k:np.concatenate([x[k] for x in data]) for k in data[0]}

    def interval(x, denominator):
        """Interpolate integer order statistics first. No fractional mean before subtraction."""
        check(x.dtype.kind=='i' and len(x)==2501, 'integer bootstrap totals required')
        ordered = np.sort(x[1:])
        def quantile(numerator):
            lo, remainder = divmod(numerator*(len(ordered)-1),40)
            return ((40-remainder)*int(ordered[lo])+remainder*int(ordered[lo+1]))/(40*denominator)
        return [int(x[0])/denominator, quantile(1), quantile(39)]

    def summarize(which):
        n = len(SEEDS)
        delta = {k:v-out[which][k] for k,v in out['bank'].items()}
        def stats(k, x):
            scale = 43200 if k in ('gain','end','worst') else 1
            return interval(x.sum(1), n*x.shape[1]*scale)
        summary = {stage:{k:stats(k,x[:,s]) for k,x in delta.items()}
                   for stage,s in [('all',slice(None)),('late',slice(6,None))]}
        summary['cumulative'] = interval(delta['cost'].sum(1),n)
        summary['trend'] = interval(delta['cost'][:,6:].sum(1)-delta['cost'][:,:3].sum(1),n*3)
        s = summary['late']
        gain = stats('gain',out['bank']['gain'][:,6:])
        summary['gain'] = gain
        summary['checks'] = dict(cost=s['cost'][2]<0., trend=summary['trend'][2]<0.,
            total=summary['cumulative'][2]<0., accuracy=s['end'][1]>-.01,
            held=s['held'][1]>=-.05, old=summary['all']['worst'][2]<.005,
            gain=gain[1]>0., speed=s['stable'][2]<0., joint=s['stable'][2]<0.)
        return summary
    return {mode:summarize(mode) for mode in ARMS[1:]}


def audit(wait: int=0) -> dict:
    """Read completed and atomically published logs as independent jobs finish."""
    torch.set_num_threads(1)
    cases, exam, panel, ties = prepare()
    net = Frozen()
    records, data, hashes = {}, {}, {}
    reference = None
    deadline = time.monotonic()+wait
    while len(records)<len(SEEDS):
        for seed in SEEDS:
            path = DIR/f'{seed}.json'
            if seed in records or not path.is_file():
                continue
            blob = path.read_bytes()
            case = json.loads(blob)
            check(case['seed']==seed, 'unexpected seed')
            if reference is None:
                reference = case['inputs']
                validate_sources(reference, panel)
            check(case['inputs']==reference, 'inconsistent inputs')
            records[seed],data[seed] = subject(seed, case['arms'], net, cases, exam)
            hashes[str(seed)] = sha256(blob).hexdigest()
            summary = records[seed]['arms']
            print(seed, len(records), [(a,summary[a]['events']['teaching'],
                  sum(v['passed'] for v in summary[a]['rows'])) for a in ARMS], flush=True)
        if len(records)<len(SEEDS):
            if time.monotonic()>=deadline:
                raise RuntimeError('Not all records present')
            time.sleep(3)
    ordered = [records[s] for s in SEEDS]
    for s in SEEDS:
        check(digest(DIR/f'{s}.json')==hashes[str(s)], 'changed log')
    validate_sources(reference, panel)
    arrays = {m:{k:np.stack([data[s][m][k] for s in SEEDS]) for k in ('hits','paid','old')} for m in ARMS}
    proof = {f'{m}_{k}':array_digest(v) for m,r in arrays.items() for k,v in r.items()}
    sources = [PANEL, SPACE, FIT, MAPS, MAPS.with_suffix('.json'), Path(__file__),
               Path(prior.__file__), DATA.parent/'strait41_audit.py', DATA.parent/'strait41_alias_audit.py']
    return dict(arms={k:prior.total(ordered,k) for k in ARMS},
                common_low={k:prior.common(ordered,k) for k in ARMS[1:]},
                pairs=draws(arrays), arrays=proof, ties=ties, sources={p.name:digest(p) for p in sources},
                logs=hashes, unique_menus=sum(r['menus'] for r in ordered),
                unique_games=sum(r['unique_games'] for r in ordered), students=records)


def compare(path: Path) -> None:
    """Optional read-only check against a main scoring NPZ and paired summaries."""
    audited = json.loads(OUT.read_bytes())
    with np.load(path,allow_pickle=False) as z:
        for k,value in audited['arrays'].items():
            x = z[k]
            check(x.dtype.kind in 'iu' and x.min()>=0 and x.max()<=360, 'invalid main counts')
            check(array_digest(x)==value, 'different main counts '+k)
            print('matched', k, x.shape)
    scored = json.loads(path.with_suffix('.json').read_bytes())
    check(audited['logs']==scored['files'], 'source logs')
    for mode in ARMS:
        costs = scored['ledger'][mode]
        arm = audited['arms'][mode]
        event = arm['events']
        check(costs['paid']==[event['teaching_correct'],event['teaching']] and
              costs['review']==[event['review_correct'],event['review']] and
              costs['nonzero']==event['nonzero'] and
              costs['calls']==event['teaching_calls']+event['review_calls'], 'prequential ledger')
        check(costs['last']==arm['end'] and costs['peak']==arm['peak'] and
              costs['guard']==dict(checks=event['checks'], clips=event['clips'],
                                  reversed=event['wrong_half']), 'resources and guard')
    for mode, row in audited['pairs'].items():
        if row['checks']!=scored['gates'][mode]:
            changed = {k for k,v in row['checks'].items() if v!=scored['gates'][mode][k]}
            check(changed <= {'speed','joint'} and row['late']['stable'][2]==0.,
                  'different nonboundary gates')
            print('strict boundary, use integer audit',mode,sorted(changed))
        for stage in ('all','late'):
            for key, expected in row[stage].items():
                actual = scored['difference'][mode][stage][key]
                np.testing.assert_allclose(expected, actual, rtol=0., atol=1.e-12)
        np.testing.assert_allclose(row['cumulative'], scored['cumulative'][mode][-1], atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(row['trend'], scored['difference'][mode]['late_minus_early']['cost'],
                                   atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(row['gain'], scored['estimate']['bank']['late']['gain'],
                                   atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(row['late']['stable'],
                                   scored['common_low'][mode]['late']['difference']['stable'],
                                   atol=1.e-12, rtol=0.)
        print('matched paired intervals',mode)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--wait', type=int, default=0)
    cli.add_argument('--compare', type=Path)
    args = cli.parse_args()
    if args.compare:
        compare(args.compare)
    else:
        result = audit(args.wait)
        output = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        if OUT.exists():
            check(json.loads(OUT.read_bytes())==json.loads(output), 'independent audit changed')
        else:
            with OUT.open('x') as f:
                f.write(output)
        print('passed', result['pairs'])
