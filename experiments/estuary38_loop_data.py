"""E38. Reconstruct fresh Taskmaster-1 WOZ inputs, never export any text or IDs."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import random

from analysis.cove_dialog_coverage import OPTIONS
from experiments.berth_dialog import PAIRS, N, pool, match_new, download, require


def available(raw: bytes) -> dict:
    """Remove prior dialogue and sentence allocations. Keep one copy per new sentence."""
    rows, ids, seen = pool(raw)
    rng = random.Random(3713)
    for group in match_new(rows,seen).values():
        rng.shuffle(group)
        for pair in group[:PAIRS*N]:
            ids.update(r[1] for r in pair)
            seen.update(r[2] for r in pair)
    require(len(ids)==len(seen)==3304,'Previous partitions')
    texts = {s for combo in seen for s in combo}
    mapping = {d+'.'+name:(d,y) for d,a,b in OPTIONS
               for y,side in ((1,a),(-1,b)) for name in side}
    unique = defaultdict(list)
    for tag,uid,combo,h in rows:
        if (tag not in mapping or uid in ids or combo[1] in texts
                or len(h[-1][1])>120 or len(h[-1][1])<4):
            continue
        domain,side = mapping[tag]
        unique[uid].append((domain,side,uid,combo[1],h[-1][1],len(h)))
    return unique


def coverage(raw: bytes) -> None:
    groups = available(raw)
    seen = Counter(k[3] for rows in groups.values() for k in rows)
    solitary = Counter()
    same = defaultdict(Counter)
    for rows in groups.values():
        for r in rows:
            if seen[r[3]]==1:
                solitary[r[:2]] += 1
        for a,b in zip(rows,rows[1:]):
            if seen[a[3]]==seen[b[3]]==1 and a[0]==b[0]:
                same[a[0]][a[1],b[1]] += 1
    print('Conversations',len(groups),'Unique',solitary,'Natural pairs',dict(same))


if __name__ == '__main__':
    coverage(download())

DOMAINS = ('pizza_ordering','auto_repair','uber_lyft')
NATURAL = ('restaurant_reservation','movie_ticket','coffee_ordering')
PEOPLE = 6
CORNERS = [(1,1), (1,-1), (-1,1), (-1,-1)]


def split(raw: bytes) -> tuple:
    """Make 6×3 lessons and a separate natural same-dialogue challenge."""
    groups = available(raw)
    rng = random.Random(38071)
    freq = Counter(k[3] for rows in groups.values() for k in rows)
    ids = set()
    text, tags, order = [], [], []
    digest = sha256()
    def emit(r: tuple) -> int:
        d,y,uid,key,words,j = r
        digest.update(f'{uid}/{j}/{y}'.encode())
        text.append(words)
        tags.append(y)
        order.append(j)
        return len(text)-1
    pools = {}
    for d in DOMAINS:
        pools[d] = {}
        for y in (1,-1):
            rows = [r for seq in groups.values() for r in seq
                    if r[:2]==(d,y) and freq[r[3]]==1 and r[2] not in ids]
            rng.shuffle(rows)
            # Preserve conversations having both signs for the second allocation.
            rows.sort(key=lambda r:any(k[1]!=y for k in groups[r[2]]))
            picked = []
            for r in rows:
                if r[2] not in ids:
                    picked.append(r)
                    ids.add(r[2])
                if len(picked)==48:
                    break
            require(len(picked)==48, d+' '+str(y)+' capacity '+str(len(picked)))
            rng.shuffle(picked)
            pools[d][y] = picked
    streams = []
    def take(d: str, y: int) -> int:
        return emit(pools[d][y].pop())
    for i in range(PEOPLE):
        stream = []
        for j in range(3):
            d = DOMAINS[(i+j)%3]
            support = [(take(d,a),take(d,b)) for a,b in CORNERS]
            rng.shuffle(support)
            quiz = []
            for _ in range(2):
                before = [take(d,y) for y in (1,-1)]
                after = [take(d,y) for y in (1,-1)]
                quiz.extend((a,b) for a in before for b in after)
            rng.shuffle(quiz)
            stream.append((support,quiz))
        streams.append(stream)
    require(len(ids)==len(text)==288,'Controlled dialogue count')
    secondary = []
    for d in NATURAL:
        by = defaultdict(list)
        for uid,seq in groups.items():
            subset = [r for r in seq if r[0]==d and freq[r[3]]==1]
            for a,b in zip(subset,subset[1:]):
                by[a[1],b[1]].append((a,b))
        for k in by:
            rng.shuffle(by[k])
        for _ in range(min(3,min(len(by[t]) for t in CORNERS))):
            chosen = []
            for k in sorted(CORNERS,key=lambda t:len(by[t])):
                hit = next(((a,b) for a,b in by[k] if a[2] not in ids),None)
                if hit is None:
                    break
                ids.add(hit[0][2])
                chosen.append(hit)
            if len(chosen)<4:
                for a,_ in chosen:
                    ids.remove(a[2])
                break
            rng.shuffle(chosen)
            secondary.append((d,[(emit(a),emit(b)) for a,b in chosen]))
    ns = len(secondary)
    require(ns>=3 and len(ids)==288+4*ns,'Natural allocation')
    require(len(set(text))==len(text),'Text repetition')
    digest.update(repr((streams,secondary)).encode())
    stats = dict(split=digest.hexdigest(),primary_users=288,prior_excluded=3304,
                 total=len(ids),sentences=len(text),
                 natural=dict(Counter(d for d,_ in secondary)),max_length=max(map(len,text)))
    return text,tags,streams,[q for _,q in secondary],stats
