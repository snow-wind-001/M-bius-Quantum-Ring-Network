"""Audit every E26 purchase, request and held-out diagnostic from the immutable live log."""
from __future__ import annotations

import json

import numpy as np

from experiments.fjord_engine import SEEDS as OLD_SEEDS, draw
from experiments.sounder_engine import (
    ARMS, AT, DATA, FRESH, LOCK, OLD, OUT as LIVE, PRIOR, ROOT, SEEDS, SHADOW, VIEWS,
    Student, check, closest, curriculum, digest, encode, load, request,
)
from mqr.go import GoBoard
from mqr.studies.shoal_loop import TEXTS

CHECKS = ROOT/'analysis/sounder_engine_checks.md'
CHECK_LOCK = '3ade8cadb23b309912207d582b912deee888f5f9e753e35443f4da39ec2755d3'
OUT = DATA/'sounder_engine.json'
NAMES = ARMS+SHADOW
BOOT = 5000
CAP = 8


def previous() -> set:
    history = {tuple(draw(seed*1000+p*100+j, p)[0].move_history) for seed in OLD_SEEDS
               for p in range(4) for j in range(16)}
    check(len(history) == 1024, 'incomplete previous training')
    for file in ('shoal_engine_games', 'shoal_engine_seven_games'):
        rows = json.loads((DATA/(file+'.json')).read_text())
        history.update(tuple(e['history']) for e in rows.get('exams', {}).values())
        for stream in rows['streams'].values():
            history.update(tuple(e['history']) for e in stream['warm'])
            history.update(tuple(g['history'][:t]) for arm in stream['games'].values()
                           for g in arm for t in AT)
    return history


def panel(data: dict) -> tuple:
    sheets, ids = [], set()
    for i in range(192):
        row = data['panels'][str(i)]
        b = GoBoard(10)
        for a in row['history']:
            b.play(a)
        ids.add(tuple(row['history']))
        check(b.is_legal(row['ref']) and all(b.is_legal(a) for p in row['pairs'] for a in p),
              'invalid panel')
        target = np.array([closest([row['ref']], p, 0) for p in row['pairs']])-.5
        vote = np.sign(np.array(row['votes'])-.5)
        sheets.append([vote*target, -target, -target*(vote==0)])
    check(len(ids)==192, 'duplicate exams')
    return np.array(sheets), ids


def audit(data: dict, streams: list, panels: set) -> dict:
    check(data['plan']==LOCK and data['old']==OLD==digest(PRIOR) and
          data['fresh']==FRESH==digest(VIEWS) and digest(CHECKS)==CHECK_LOCK, 'stale inputs')
    prior = previous()
    count = commits = purchases = 0
    all_ids = set()
    max_drift = 0.
    for seed, s in zip(SEEDS, streams):
        check(curriculum(seed)==(s['roles'],s['stream']), 'curriculum')
        used = set()
        for arm in ARMS:
            carry = None
            for j, g in enumerate(s['games'][arm]):
                count += 1
                h = g['history']
                max_drift = max(max_drift, g['drift'])
                check(carry is None or carry==h[0], 'broken continuation')
                carry = h[8]
                b = GoBoard(10)
                for k, move in enumerate(h):
                    if k in AT:
                        commits += 1
                        pos = AT.index(k)
                        ref = g['events'][pos]
                        _, _, bit = request(s['roles'], s['stream'], 4*j+pos)
                        check(ref['ref'] < 100 and b.is_legal(ref['ref'])
                              and all(b.is_legal(a) for a in ref['pair']), 'point')
                        truth = closest([ref['ref']], ref['pair'], 0)^bit
                        check(move==ref['pair'][ref['proposals'][0][0]], 'physical action')
                        used.add(tuple(h[:k]))
                        purchases += int(ref['proposals'][0][1])
                        for i, proposal in enumerate(ref['proposals']):
                            check(ref['correct'][i]==int(proposal[0]==truth)
                                  and proposal[1]==ref['proposals'][0][1], 'verdict')
                    b.play(move)
                check(h[-2:]==[100,100] and b.score()['margin_black']==g['score'], 'score')
        check(not used & all_ids, 'shared student prefixes')
        all_ids |= used
    check(not panels & all_ids and not (panels | all_ids) & prior, 'overlap')
    check(count==960 and commits==3840 and max_drift<1.e-12, 'audit')
    return dict(physical_games=count, live=commits, blind=len(panels), calls=commits+len(panels),
                previous_proxy_coordinates=1024, distinct_live=len(all_ids),
                total_physical_receipts=purchases, max_archive_drift=max_drift)


def trace(s: dict, name: str, keys: dict) -> dict:
    """No target, rule or user label other than ID may enter the student replay."""
    participant = Student(name)
    owner = 'guard' if name in SHADOW else name
    ix = SHADOW.index(name)+1 if name in SHADOW else 0
    bank = None if name=='char' else keys
    questions = np.stack([encode(row[k:k+2], bank) for row in TEXTS[:8]
                          for k in range(0, 8, 2)])
    events = [e for game in s['games'][owner] for e in game['events']]
    paid, hits, force, audit, size, step, omitted = np.zeros((7, 5, 7))
    path = np.zeros((5, CAP, len(questions)))
    earlier, expected, review = {}, {}, np.zeros(5)
    for index, e in enumerate(events):
        user, text, _ = request(s['roles'], s['stream'], index)
        k = s['stream'][index][1]
        state = participant.account(user)
        old = text in state.archive.tags
        if index >= 30 and k==6:
            check(np.array_equal(participant.predict(user, questions), earlier[user]),
                  'another user modified old semantic behavior')
        proposal = participant.offer(user, text, encode(text, bank), e['vote'],
                                     e['proposals'][ix][1] if name in SHADOW else None)
        check(list(proposal)==e['proposals'][ix], 'offer mismatch')
        _, buy, bias, votes, forced = proposal
        ok = e['correct'][ix]
        participant.settle(bool(ok) if buy else None)
        if old:
            check(index>=30 and k==0 and not buy, 'old request charged')
            review[user] = ok
            continue
        paid[user,k], hits[user,k], force[user,k] = buy, ok, forced
        audit[user,k] = int(forced and abs(bias)>=.70)
        size[user,k] = votes
        omitted[user,k] = int(not buy and not ok)
        step[user,k] = abs(state.archive.read(text)-bias)
        expected[(user, text)] = state.paid[-1].evidence if buy else bias
        if buy:
            path[user,len(state.paid)] = participant.predict(user, questions)
        if k==5:
            earlier[user] = participant.predict(user, questions)
    check(participant.fee==s['fees'][name]==int(paid.sum()), 'bill')
    resident = 0
    for user, state in participant.users.items():
        n = len(state.paid)
        path[user,n+1:] = path[user,n]
        check(np.array_equal(participant.predict(user, questions), path[user,n]),
              'unpaid or cross-user change')
        resident += state.archive.bank.nbytes + sum(t.key.nbytes+8 for t in state.paid)
        resident += sum(a.keys.nbytes+a.signs.nbytes for a in state.sources)
    before = np.stack([earlier[u] for u in range(5)])
    flips = [abs(np.sign(participant.users[u].archive.read(t))-np.sign(x))>0
             for (u,t),x in expected.items()]
    check(all(np.sign(participant.users[u].read(t))==np.sign(x)
              for (u,t),x in expected.items()), 'registered direction changed')
    return dict(paid=paid, hits=hits, forced=force, verification=audit, support=size,
                review=review, step=step, mistakes_skipped=omitted, direction=np.sign(path),
                before=np.sign(before), numerical_bytes=resident, sign_changes=np.sum(flips),
                exact_zero=sum(x==0. for x in expected.values()))


def hit_times(curves: np.ndarray) -> tuple:
    """First and sustained threshold at budget positions 0..7. Failure sentinel 8."""
    reached = curves>=.80
    return (np.where(reached.any(-1), reached.argmax(-1), CAP),
            CAP-np.cumprod(reached[...,::-1], axis=-1).sum(-1))


def coefficients(direction: np.ndarray, signs: np.ndarray, tests: np.ndarray) -> np.ndarray:
    """Expected binary action accuracy is .5 + coefficient vector @ panel means."""
    weighted = signs*tests
    if direction.ndim==4:
        weighted = weighted[:, :, None, :]
    return (np.stack([direction, direction==0., direction!=0.], -1)*weighted[...,None]).sum(-2) / (
        tests.sum(-1).reshape(*tests.shape[:2], *([1]*(direction.ndim-2))))


def interval(mean: float, boot: np.ndarray) -> list:
    return [float(mean), *np.quantile(boot, [.025,.975]).tolist()]


def group(pop: dict, mask: np.ndarray, tests: np.ndarray, sign: np.ndarray, weights: np.ndarray,
          panel_mean: np.ndarray, panels: np.ndarray, detailed: bool) -> dict:
    n = len(mask)
    users = int(mask.sum(1)[0])
    check(users and np.all(mask.sum(1)==users), 'unbalanced subjects')
    k = n*users
    summary, raw = {}, {}
    for name, path in pop.items():
        def subset(z: np.ndarray) -> np.ndarray:
            return z[mask].reshape(n, users, *z.shape[2:])
        def metric(values: np.ndarray) -> tuple:
            v = values.reshape(n,-1).mean(1)
            return (float(v.mean()), weights@v)
        def exam(coef: np.ndarray, offset: float=.5) -> tuple:
            c = coef.mean(1)
            return (float(offset + c.mean(0)@panel_mean),
                    offset+np.sum((weights@c)*panels, axis=1))
        cost, hit = subset(path['paid']), subset(path['hits'])
        co = subset(coefficients(path['direction'], sign, tests))
        before = subset(coefficients(path['before'], sign, tests))
        curves = .5 + co@panel_mean
        first, sustained = hit_times(curves)
        row = dict(online=metric(hit), initial=metric(hit[..., :6]), return_new=metric(hit[...,6]),
                   return_old=metric(subset(path['review'])), spend=metric(cost.sum(-1)),
                   first_six_cost=metric(cost[..., :6].sum(-1)), seventh_cost=metric(cost[..., 6]),
                   exam=exam(co[:, :, -1]), before=exam(before), gain=exam(co[:, :, -1]-before, 0.))
        if detailed:
            sim = .5 + (panels@co.reshape(-1,3).T).reshape(BOOT,n,users,CAP)
            b_first, b_sustained = hit_times(sim)
            for title, point, scores in [('n80', first, b_first), ('sustained', sustained, b_sustained),
                                         ('success', first<CAP, b_first<CAP),
                                         ('end_success', curves[..., -1]>=.8, sim[..., -1]>=.8)]:
                row[title] = (point.mean(), (weights*scores.mean(2)).sum(1))
            del sim, b_first, b_sustained
        summary[name] = dict(users=k, hit=int((first<CAP).sum()),
                             end_hit=int((curves[..., -1]>=.8).sum()), n80=float(first.mean()),
                             sustained=float(sustained.mean()), curve=curves.mean((0,1)).tolist(),
                             cumulative=(first[...,None]<=np.arange(CAP)).mean((0,1)).tolist(),
                             billed=int(cost.sum()), skipped=int(cost.size-cost.sum()),
                             mistakes_skipped=int(subset(path['mistakes_skipped']).sum()),
                             forced=int(subset(path['forced']).sum()),
                             verification=int(subset(path['verification']).sum()))
        raw[name] = row
    for name, row in raw.items():
        summary[name]['values'] = {m:interval(x,z) for m,(x,z) in row.items()}
        summary[name]['guard_minus'] = {m:interval(raw['guard'][m][0]-x,raw['guard'][m][1]-z)
                                        for m,(x,z) in row.items()}
    return summary


def aggregate(streams: list, pop: dict, panel_data: np.ndarray) -> tuple:
    rng = np.random.default_rng(26262)
    def weights(n: int) -> np.ndarray:
        return rng.multinomial(n, np.ones(n)/n, BOOT)/n
    sw, bw = weights(len(streams)), weights(len(panel_data))
    kind = np.array([[x['kind'] for x in s['roles']] for s in streams])
    sign = np.array([[1.-2*np.asarray(x['bits']) for x in s['roles']] for s in streams])
    order = np.array([[np.argsort(x['order']) for x in s['roles']] for s in streams])
    all_topics = np.ones_like(sign, bool)
    shared = kind=='shared'
    all_users = np.ones_like(kind, bool)
    groups = dict(all=(all_users, all_topics), shared=(shared, all_topics),
                  nonshared=(~shared, all_topics), weak=(kind=='weak', all_topics),
                  independent=(kind=='independent', all_topics), prior_six=(all_users, order<6),
                  seventh=(all_users, order==6), unseen=(all_users, order==7),
                  unseen_shared=(shared, order==7), unseen_nonshared=(~shared, order==7),
                  random=(all_users, all_topics), random_shared=(shared, all_topics),
                  random_nonshared=(~shared, all_topics))
    for i in range(5):
        groups['stage'+str(i+1)] = (all_users & (np.arange(5)==i), all_topics)
    reports = {}
    for label, (users, tests) in groups.items():
        board = panel_data[:, :, int(label.startswith('random'))]
        detailed = label in ('all', 'shared', 'nonshared', 'weak', 'independent', 'random')
        reports[label] = group(pop, users, np.repeat(tests, 4, axis=2),
                               np.repeat(sign, 4, axis=2), sw, board.mean(0), bw@board, detailed)
    return reports, sw


def main() -> None:
    data = json.loads(LIVE.read_text())
    streams = [data['streams'][str(k)] for k in SEEDS]
    panels, ids = panel(data)
    checks = audit(data, streams, ids)
    pop, keys = {}, load()
    for name in NAMES:
        rows = [trace(s, name, keys) for s in streams]
        pop[name] = {k:np.stack([z[k] for z in rows]) for k in rows[0]}
    reports, sw = aggregate(streams, pop, panels)
    budgets = {}
    for arm, x in pop.items():
        charge = x['paid'].sum((1,2))
        delta = pop['guard']['paid'].sum((1,2))-charge
        budgets[arm] = dict(total=int(charge.sum()), individual=charge.astype(int).tolist(),
                            guard_minus=interval(delta.mean(), sw@delta),
                            exact_ties=int(x['exact_zero'].sum()),
                            sign_changes=int(x['sign_changes'].sum()),
                            numerical_bytes=float(x['numerical_bytes'].mean()),
                            peak_number_bytes=int(x['numerical_bytes'].max()),
                            mean_absolute_update=float(x['step'][x['paid']==1].mean()))
        if arm in ARMS:
            games = [g for s in streams for g in s['games'][arm]]
            n = [len(g['history']) for g in games]
            budgets[arm].update(games=len(games), wins=sum(g['score']>0 for g in games),
                                margin=np.mean([g['score'] for g in games]),
                                length=np.mean(n), minimum=min(n), maximum=max(n))
    check(sum(budgets[arm]['total'] for arm in ARMS)==checks['total_physical_receipts'], 'charges')
    condition = dict(lower_cost=budgets['local']['guard_minus'][2]<0.,
                     shared_quality=reports['shared']['local']['guard_minus']['exam'][1]>=-.03,
                     nonshared_quality=reports['nonshared']['local']['guard_minus']['exam'][1]>=-.03)
    stats = dict(parent=digest(LIVE), checks=checks, additional=CHECK_LOCK, criteria=condition,
                 passed=all(condition.values()), ledger=budgets, groups=reports,
                 correct_direction_exam=(.5+panels[:,0,:].mean(0)).tolist())
    OUT.write_text(json.dumps(stats, allow_nan=False, separators=(',', ':'))+'\n')
    print('checked',checks, condition, stats['correct_direction_exam'])
    for name in NAMES:
        print(name, budgets[name]['total'], budgets[name]['guard_minus'],
              *[reports[k][name]['guard_minus']['exam'] for k in ('shared','nonshared')])


if __name__=='__main__':
    main()
