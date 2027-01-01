"""E42B stream audit. Direct FIFO, frozen spatial weights, ordinary posterior tables."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from analysis.strait41_audit import (
    GoBoard, L, R, TIMES, canonical, check, decisions, heuristic, menu, replay,
)
from analysis.strait41_alias_audit import DATA, curriculum, estimates
from mqr.studies.strait41_space import Spatial, SYMMETRY
from mqr.studies.strait41_tape import Tape

ARMS = ('bank', 'solo', 'five')
SEEDS = tuple(range(42101, 42119))
DIR = DATA / 'crossing42_games'
OUT = DATA / 'crossing42_audit.json'
PANEL = DATA / 'crossing42_online.json'
FIT = DATA / 'crossing42_fit_rank.json'
MAPS = DATA / 'crossing42_score.npz'
THRESHOLD = 34560


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def prepare() -> tuple:
    """Check the sealed evaluation data. No teacher is loaded or queried."""
    identity = json.loads(MAPS.with_suffix('.json').read_bytes())['sources']
    for path in (FIT, PANEL, MAPS):
        check(digest(path) == identity[path.name], 'mismatched '+path.name)
    data = json.loads(PANEL.read_bytes())
    rows = data['panels']
    starts, boards, _ = replay(rows, range(4560, 4680))
    pts = np.array([r['points'] for r in rows])
    labels = np.array([r['ownership'] for r in rows])
    truths = {}
    for sign in (1, -1):
        truth, _, tied = decisions(sign * labels, pts, True)
        truths[sign] = truth.reshape(9, -1)
    check(np.array_equal(tied.reshape(9, -1), truths[1] == truths[-1]), 'tie or sign reversal')
    tie = (pts[:, R] < pts[:, L]).ravel()
    with np.load(MAPS, allow_pickle=False) as z:
        fields = z['online_rank_scores']
        guesses = decisions(fields, pts, False)[0]
        counts = (guesses.reshape(9, -1)==truths[1]).reshape(9, 120, 360).sum(2)
        np.testing.assert_array_equal(counts, z['online_rank_correct'])
    deltas = {}
    for axis in (0, 1):
        for cue in range(3):
            x = estimates(fields, pts, axis, cue)
            deltas[axis, cue] = (x[:, R] - x[:, L]).reshape(-1, 3)
    return (truths, tie, deltas), starts | boards, data['inputs'], int(tied.sum())


def validate_sources(keys: dict, panel: dict) -> None:
    """Compare all local file references, and engine hashes against the recorded exam."""
    needed = {'engine', 'weights', 'experiments/crossing42_run.py', 'experiments/crossing42_predict.py',
              'analysis/results/crossing42_fit_rank.json', 'analysis/crossing42_stream_plan.md',
              'mqr/studies/crossing42_student.py', 'analysis/results/berth_text.json'}
    check(needed <= keys.keys(), 'incomplete input manifest')
    for name, value in keys.items():
        if name in ('engine', 'weights'):
            check(value == panel[name], 'different teacher')
        else:
            path = DATA.parents[1] / name if '/' in name else DATA / name
            check(digest(path) == value, 'changed dependency '+name)


class Frozen:
    """Use the original Spatial module and weights on CPU with independent orientation handling."""

    def __init__(self):
        current = json.loads(FIT.read_bytes())
        check(current['mode']=='rank', 'wrong model')
        self.models = []
        for seed in ('4101', '4102'):
            path = Path.home() / '.cache' / 'mqr-crossing42' / f'rank_{seed}.pt'
            net = Spatial()
            state = torch.load(path, map_location='cpu', weights_only=True)
            signature = sha256()
            for key, value in sorted(state.items()):
                signature.update(key.encode())
                signature.update(value.numpy().tobytes())
            check(signature.hexdigest()==current['models'][seed]['final'], 'checkpoint mismatch')
            net.load_state_dict(state)
            self.models.append(net.eval())

    @torch.no_grad()
    def maps(self, x: np.ndarray) -> np.ndarray:
        """[3,32,10,10] FIFO observations -> three 100-point ownership estimates."""
        augmented = np.stack([x.reshape(3, 32, 100)[..., index] for index in SYMMETRY])
        batch = torch.from_numpy(augmented.copy().reshape(8, 3, 32, 10, 10))
        restore = torch.as_tensor(SYMMETRY.argsort(1))[:, None].expand(8, 3, 100)
        values = [net(batch).gather(2, restore).mean(0).numpy().astype(float) for net in self.models]
        return (values[0]+values[1])/2.


def choose(x: np.ndarray, post: np.ndarray, policy: str, k: int, paid: int) -> tuple:
    """Compute expected information as the mean KL, before seeing a verdict."""
    if policy == 'review':
        return 0, False, 0.
    right = .5 + .47*np.tanh(6*(x[R]-x[L]))
    q = np.stack((right, 1.-right), axis=1)
    mixture = (q*post).sum((1, 2))[:, None, None]
    kl = q*np.log(q/mixture)+(1.-q)*np.log((1.-q)/(1.-mixture))
    gains = np.maximum(0., (post*kl).sum((1, 2)))
    selected = int(np.argmax(np.round(gains, 10)))
    value = float(gains[selected])
    buy = k<5 if policy == 'five' else k==0 or (paid<8 and value>=.065)
    return selected if buy else 0, buy, value


def posterior(post: np.ndarray, row: np.ndarray) -> np.ndarray:
    q = .5 + .47*np.tanh(6*row)
    updated = post*np.stack((q, 1.-q))
    out = .997*updated/updated.sum()+.0005
    check(abs(out.sum()-1.)<1.e-10 and out.min()>=.0005, 'six class posterior')
    return out


def mixed(record: tuple, current: np.ndarray, frozen: bool) -> tuple:
    """Rescale both sign rows by the current meaning marginal, retaining sign conditionals."""
    post, line, margin = record
    base = post[0] - post[1]
    update = base*(current/post.sum(0))
    revised = float(update@line)
    factor = 0. if frozen else .5
    if not frozen and margin>0 and revised<.5*margin:
        factor = margin/(4.*(margin-revised))
    active = (1.-factor)*base + factor*update
    check(0.<=factor<=.5 and float(active@line)>=.75*margin-1.e-10, 'old margin')
    if not frozen and factor<.5:
        check(abs(float(active@line)-.75*margin)<1.e-10, 'too much clipping')
    return active, .5*(base+update), base, factor


def fill(b: GoBoard, style: int, r: random.Random, visits: list) -> int:
    """Regenerate continuation moves, including legal passes when no candidate remains."""
    if len(b.move_history)<48:
        if style==0:
            return menu(b, r, 1)[0]
        if style==2:
            last = b.move_history[-1]
            return min(menu(b, r, 12), key=lambda p: (p%10-last%10)**2+(p//10-last//10)**2)
    try:
        a = heuristic(b, visits)
    except ValueError as error:
        if 'empty' not in str(error) or len(b.move_history)<=48:
            raise
        return 100
    visits[a] += 1
    return a


class Clerk:
    """One student with a name dictionary and a separate immutable list of old lessons."""

    def __init__(self, policy: str, tasks: list):
        self.mode = policy
        self.tasks = tasks
        self.names = {}
        self.archives = []
        self.posts = []
        self.readouts = []
        self.lowest = 1.
        self.peak = 0
        self.counts = dict.fromkeys((
            'games', 'actions', 'moves', 'teaching', 'teaching_correct', 'teaching_calls',
            'review', 'review_correct', 'review_calls', 'nonzero', 'checks', 'clips',
            'anchors', 'wrong_half', 'unsafe_half', 'first_paid', 'first_correct',
        ), 0)

    def begin(self, index: int) -> None:
        self.key = self.tasks[index][1]
        if self.mode=='solo' or self.key not in self.names:
            self.names[self.key] = np.ones(3)/3.
        self.cards = []
        self.trace = [np.vstack([self.names[self.key]]*2)/2.]
        self.plasticity = []
        self.verify()

    def recall(self, index: int) -> tuple:
        key = self.tasks[index][1]
        return mixed(self.archives[index], self.names[key], self.mode=='solo')

    def memory(self) -> int:
        return 8*(3*len(self.names) + 60*((len(self.archives)+5)//6))

    def verify(self) -> None:
        self.peak = max(self.peak, self.memory()+8*(6+3*len(self.cards)))
        for j, (_, normal, margin) in enumerate(self.archives):
            if margin <= 0:
                continue
            active, half, _, factor = self.recall(j)
            ratio = float(normal@active)/margin
            check(ratio>=.75-1.e-7, 'ratio below bound')
            self.lowest = min(ratio, self.lowest)
            self.counts['checks'] += 1
            self.counts['clips'] += int(self.mode!='solo' and factor<.5-1.e-9)
            self.counts['wrong_half'] += int(normal@half < -1.e-10)
            self.counts['unsafe_half'] += int(normal@half < .75*margin-1.e-10)

    def update(self, row: np.ndarray, record: list) -> None:
        prior = self.trace[-1]
        revised = posterior(prior, row)
        if not self.cards:
            np.testing.assert_allclose(revised.sum(0), .997*prior.sum(0)+.001, rtol=0., atol=1.e-12)
        step = float(np.linalg.norm(revised-prior))
        np.testing.assert_allclose(record, [step, 1., 0], rtol=0., atol=1.e-10)
        self.counts['nonzero'] += int(step>1.e-12)
        self.names[self.key] = revised.sum(0)
        self.trace.append(revised)
        self.cards.append(row)
        self.plasticity.append(step)
        self.verify()

    def seal(self, record: dict) -> None:
        final = self.trace[-1]
        signed = final[0]-final[1]
        eligible = [z for z in self.cards if z@signed>2.e-9]
        normal = min(eligible, key=lambda a: round(float(a@signed), 10), default=np.zeros(3))
        margin = float(normal@signed)
        check(abs(margin-record['margin'])<1.e-9, 'stored anchor')
        check(len(self.cards)==record['paid'] and
              (len(self.cards)==5 if self.mode=='five' else 1<=len(self.cards)<=8), 'bill')
        np.testing.assert_allclose(final.ravel(), record['post'], rtol=0., atol=1.e-9)
        np.testing.assert_allclose(signed, record['weights'], rtol=0., atol=1.e-9)
        self.posts.append((np.stack(self.trace), sum(self.plasticity)))
        self.archives.append((final, normal, margin))
        self.counts['anchors'] += int(margin>0)
        self.verify()
        self.readouts.append([self.recall(k)[:3] for k in range(len(self.archives))])

    def inspect(self, logged: dict) -> None:
        check(logged['peak']==self.peak and logged['end']==self.memory(), 'storage bytes')
        g = logged['guard']
        check((g['checks'], g['clips'], g['reversed']) ==
              tuple(self.counts[k] for k in ('checks','clips','wrong_half')), 'anchor totals')
        check(abs(self.lowest-g['ratio'])<1.e-7, 'observed minimum')


def fields(model: Frozen, logs: dict, exam: set) -> dict:
    """Build an offline prefix cache without consulting events, labels, lesson keys or signs."""
    prefixes = sorted({tuple(game['history'][:48]) for arm in logs.values() for game in arm['games']})
    output = {}
    # Preserve the temporal axis of each CPU batch. Moving an identical endpoint
    # to a different reduction lane can alter its last digits.
    for prefix in prefixes:
        board, tape = GoBoard(10), Tape(direct=True)
        for t, move in enumerate(prefix, 1):
            tape.play(board, move)
            if t>=8 and t%4==0:
                check(canonical(board) not in exam, 'overlap with independent evaluation')
            if t in TIMES and prefix[:t] not in output:
                output[prefix[:t]] = model.maps(tape.read())
    return output


def game(seed: int, clerk: Clerk, index: int, style: int, review: bool, offset: int,
         logs: list, cache: dict, checked: set) -> None:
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
    for depth, move in enumerate(history):
        if depth not in TIMES:
            if original not in checked:
                expected = menu(b, opening, 1)[0] if depth<8 else fill(b, style, r, visits)
                check(move==expected, 'continuation mismatch')
            b.play(move)
            continue
        k = TIMES.index(depth)
        event = row['events'][k]
        points = menu(b, random.Random(421100000+seed*1000+number*10+k), 16)
        prefix = tuple(b.move_history)
        board_values = cache[prefix]
        x = estimates(board_values[None], [points], axis, cue)[0]
        np.testing.assert_allclose(event['x'], x, rtol=0., atol=1.e-12)
        p = clerk.trace[-1]
        policy = 'review' if review else clerk.mode
        j, buy, info = choose(x, p, policy, k+offset, len(clerk.cards))
        weights = clerk.recall(index)[0] if review else p[0]-p[1]
        a, c = int(L[j]), int(R[j])
        delta = x[c]-x[a]
        value = float(weights@delta)
        action = int(value>1.e-12 or (abs(value)<=1.e-12 and points[c]<points[a]))
        check(points==event['points'] and event['buy'] is buy and [a,c]==event['ij']
              and event['act']==action and abs(event['gain']-info)<1.e-9
              and move==points[(a,c)[action]], 'decision or buy before label')
        b.play(move)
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
            clerk.update((2*bit-1)*delta, event['change'])
    check(b.game_over, 'no terminal board')
    checked.add(original)
    clerk.counts['games'] += 1
    clerk.counts['moves'] += len(history)


def ledger(seed: int, policy: str, log: dict, tasks: list, cache: dict, checked: set) -> Clerk:
    rng = random.Random(f'stream42/{seed}')
    clerk = Clerk(policy, tasks)
    check(len(log['games'])==21 and len(log['lessons'])==9, 'course count')
    for i in range(9):
        clerk.begin(i)
        for j, style in enumerate(rng.sample(range(3),2)):
            game(seed, clerk, i, style, False, j*8, log['games'], cache, checked)
        clerk.seal(log['lessons'][i])
        if i%3==2:
            game(seed, clerk, i//3, rng.randrange(3), True, 0, log['games'], cache, checked)
    clerk.inspect(log)
    return clerk


def mark(student: Clerk, exam: tuple) -> list:
    """Grade all paid prefixes and three counterfactual recalls at every closure."""
    truth, tie, slopes = exam
    rows = []
    for k, (target, _, axis, cue, sign) in enumerate(student.tasks):
        post, length = student.posts[k]
        hidden = target%3 if axis else target//3
        public = target//3 if axis else target%3
        side = int(sign==-1)
        y = truth[sign][target]
        delta = slopes[axis, cue]
        closed = np.array([table[k] for table in student.readouts[k:]])
        signed = post[:, 0]-post[:, 1]
        check(np.max(np.abs(signed[0]))==0., 'nonzero prior')
        weights = np.vstack((signed, sign*np.eye(3)[hidden], closed.reshape(-1,3)))
        scores = weights @ delta.T
        choices = np.where(abs(scores)<=1.e-12, tie, scores>0)
        hits = (choices==y).sum(1)
        n = len(post)
        trace = hits[:n].tolist()
        old, half, frozen = hits[n+1:].reshape(-1,3).T.tolist()
        check(trace[-1]==old[0]==half[0] and min(frozen)==max(frozen)==trace[-1],
              'wrong baseline for retention')
        first = next((i for i, v in enumerate(trace) if v>=THRESHOLD), 17)
        held = trace[-1]>=THRESHOLD
        stable = max((i+1 for i, v in enumerate(trace) if v<THRESHOLD), default=0) if held else 17
        m, s = post[-1].sum(0), post[-1].sum(1)
        tied = int((m.max()-m<=1.e-12).sum()>1 or (s.max()-s<=1.e-12).sum()>1)
        rows.append(dict(index=k, tied=tied, task=target, hidden_axis=axis, sign=sign, cue=int(cue==public),
                         start=trace[0], first_hit=trace[1], correct=trace[-1], given=int(hits[n]),
                         n80=first, stable=stable, passed=int(held),
                         paid=n-1, length=length, trace=trace, old=old, half=half,
                         drop=old[0]-min(old), half_drop=half[0]-min(half),
                         first_side=int(post[1].sum(1).argmax()==side), side=int(s.argmax()==side),
                         meaning=int(m.argmax()==hidden), both=int(m.argmax()==hidden and s.argmax()==side),
                         joint=int(post[-1].argmax()==3*side+hidden),
                         meaning_mass=float(m[hidden]), prior_mass=float(post[0,:,hidden].sum())))
    return rows


def subject(seed: int, actors: dict, net: Frozen, cases: tuple, exam: set) -> dict:
    """Replay the common early games, then branch to independent paid observations."""
    check(set(actors)==set(ARMS), 'arm set')
    for a, b in zip(actors['bank']['games'][:6], actors['solo']['games'][:6], strict=True):
        check(a['history']==b['history'], 'first six trajectories')
        for x, y in zip(a['events'], b['events'], strict=True):
            check(all(x[k]==y[k] for k in ('points','x','ij','act','buy','bit')), 'first actions')
    rng = random.Random(f'side42/{seed}')
    tasks = [(*row, rng.choice((1,-1))) for row in curriculum(seed)]
    check(len({a[0] for a in tasks})==9 and len({a[1] for a in tasks[:3]})==3, 'course schedule')
    cache = fields(net, actors, exam)
    checked = set()
    result = {}
    for mode in ARMS:
        clerk = ledger(seed, mode, actors[mode], tasks, cache, checked)
        result[mode] = dict(rows=mark(clerk, cases), events=clerk.counts, minimum=clerk.lowest,
                            peak=clerk.peak, end=clerk.memory())
    check(all(a['trace']==b['trace'] for a,b in
              zip(result['bank']['rows'][:3],result['solo']['rows'][:3],strict=True)),
          'first course prefixes')
    return dict(arms=result, menus=len(cache), unique_games=len(checked))


def aggregate(rows: list) -> dict:
    """All individual lessons contribute, including initial failures and nonattainment."""
    totals = {key: sum(r[key] for r in rows) for key in (
        'paid', 'passed', 'n80', 'stable', 'side', 'meaning', 'both', 'joint', 'tied', 'cue',
        'first_side', 'length', 'prior_mass', 'meaning_mass', 'correct', 'start', 'first_hit',
        'drop', 'half_drop', 'given')}
    olds = [r for r in rows if r['index']<8]
    return dict(n=len(rows), totals=totals, accuracy=totals['correct']/(43200*len(rows)),
                initial=sum(r['start']>=THRESHOLD for r in rows),
                one_pass=sum(r['stable']==1 for r in rows),
                given_pass=sum(r['given']>=THRESHOLD for r in rows),
                reached=sum(r['n80']<17 for r in rows),
                worst=totals['drop']/(43200*len(olds)) if olds else None,
                half_worst=totals['half_drop']/(43200*len(olds)) if olds else None,
                reduced=sum(r['drop']<r['half_drop'] for r in olds),
                increased=sum(r['drop']>r['half_drop'] for r in olds),
                positive=sum(r['sign']>0 for r in rows),
                ticket_hist=[sum(r['paid']==j for r in rows) for j in range(1,9)])


def total(subjects: list, mode: str) -> dict:
    selected = [s['arms'][mode] for s in subjects]
    rows = [r for s in selected for r in s['rows']]
    events = {k:sum(s['events'][k] for s in selected) for k in selected[0]['events']}
    check(events['games']==21*len(subjects) and events['actions']==8*events['games']
          and events['review']==24*len(subjects) and events['first_paid']==9*len(subjects),
          'game or action counts')
    subsets = dict(
        early=rows_by_index(rows, 0), middle=rows_by_index(rows, 1), late=rows_by_index(rows, 2),
        level=[r for r in rows if r['task']<3], change=[r for r in rows if r['task']>=3],
        positive=[r for r in rows if r['sign']==1], negative=[r for r in rows if r['sign']==-1],
        time=[r for r in rows if not r['hidden_axis']], area=[r for r in rows if r['hidden_axis']])
    return dict(events=events, minimum=min(s['minimum'] for s in selected),
                peak=max(s['peak'] for s in selected), end=max(s['end'] for s in selected),
                all=aggregate(rows), parts={k:aggregate(v) for k,v in subsets.items() if v})


def rows_by_index(rows: list, group: int) -> list:
    return [r for r in rows if r['index']//3==group]


def common(subjects: list, control: str) -> dict:
    pairs = [(a,b) for sub in subjects for a,b in zip(sub['arms']['bank']['rows'],
                                                       sub['arms'][control]['rows'], strict=True)]
    check(all(a['start']==b['start'] for a,b in pairs), 'initial signed output')
    result = {}
    for k, name in enumerate(('early','middle','late','all')):
        paired = [(a,b) for a,b in pairs if max(a['start'],b['start'])<THRESHOLD
                  and (k==3 or a['index']//3==k)]
        if not paired:
            result[name] = dict(n=0)
            continue
        result[name] = dict(n=len(paired), faster=sum(a['stable']<b['stable'] for a,b in paired),
                            slower=sum(a['stable']>b['stable'] for a,b in paired),
                            only_bank=sum(a['passed']>b['passed'] for a,b in paired),
                            only_control=sum(a['passed']<b['passed'] for a,b in paired),
                            neither=sum(not (a['passed'] or b['passed']) for a,b in paired),
                            bank=aggregate([a for a,b in paired]), control=aggregate([b for a,b in paired]))
    return result


def audit(wait: int=0) -> dict:
    """Audit each completed seed once. The optional wait tolerates still-running collection."""
    torch.set_num_threads(1)
    cases, exam, panel, ties = prepare()
    net = Frozen()
    records, hashes = {}, {}
    reference = None
    deadline = time.monotonic()+wait
    while len(records)<len(SEEDS):
        for seed in SEEDS:
            path = DIR/f'{seed}.json'
            if seed in records or not path.is_file():
                continue
            blob = path.read_bytes()
            try:
                case = json.loads(blob)
            except json.JSONDecodeError:
                if time.monotonic()>=deadline:
                    raise
                continue
            check(case['seed']==seed, 'unexpected seed')
            if reference is None:
                reference = case['inputs']
                validate_sources(reference, panel)
            check(case['inputs']==reference, 'inconsistent inputs')
            records[seed] = subject(seed, case['arms'], net, cases, exam)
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
    return dict(arms={k:total(ordered,k) for k in ARMS},
                common_low={k:common(ordered,k) for k in ARMS[1:]},
                ties=ties, sources={p.name:digest(p) for p in (PANEL,FIT,MAPS)},
                logs=hashes, unique_menus=sum(r['menus'] for r in ordered),
                unique_games=sum(r['unique_games'] for r in ordered), students=records)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--wait', type=int, default=0)
    args = cli.parse_args()
    result = audit(args.wait)
    output = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    if OUT.exists():
        check(json.loads(OUT.read_bytes())==json.loads(output), 'independent audit changed')
    else:
        with OUT.open('x') as f:
            f.write(output)
    for name, arm in result['arms'].items():
        print(name, arm['events'], arm['all'])
