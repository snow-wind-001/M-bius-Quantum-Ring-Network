"""E34 Taskmaster-1 WOZ. Source and attribution in analysis/harbor_real_coverage.md."""
from __future__ import annotations

from collections import Counter
import json
import re

from experiments.prism_real_source import allocate, clean, corpus, names


def norm(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def candidates(raw: bytes) -> tuple:
    """Exclude every E33 dialogue and repeated context pair before any E34 modeling."""
    previous = [r for rows in allocate(corpus(raw), 16)[0].values() for r in rows]
    skip = {r[1] for r in previous}
    pairs = {r[2] for r in previous}
    if len(skip) != len(pairs) or len(skip) != 1152:
        raise ValueError("E33 count")
    result = []
    for dialog in json.loads(raw):
        uid = dialog["conversation_id"]
        if uid in skip:
            continue
        turns = dialog["utterances"]
        for j in range(1, len(turns)):
            now, prev = turns[j], turns[j - 1]
            if now["speaker"] != "USER" or prev["speaker"] != "ASSISTANT":
                continue
            fields = names(now)
            if len(fields) != 1:
                continue
            pair = (norm(clean(prev["text"])), norm(clean(now["text"])))
            if pair in pairs or not all(pair):
                continue
            history = tuple((u["speaker"], clean(u["text"])[:240]) for u in turns[:j+1])
            if any(len(clean(u["text"])) > 240 for u in (prev, now)):
                continue
            result.append((next(iter(fields)), uid, pair, history))
    return result, skip, pairs


def coverage(records: list) -> dict:
    fields = sorted({x[0] for x in records})
    counts = {}
    for name in fields:
        r = [v for v in records if v[0] == name]
        if len(r) < 50:
            continue
        counts[name] = [len({x[k] for x in r}) for k in (1, 2)] + [sum(len(x[3]) >= 4 for x in r)]
    return counts

OLD = (("movie_ticket.location.theater.accept", "movie_ticket.num.tickets.accept"),
       ("pizza_ordering.name.store.accept", "pizza_ordering.type.crust.accept"))
TRANSFER = (("coffee_ordering.location.store.accept", "coffee_ordering.preference.accept"),
            ("restaurant_reservation.location.restaurant.accept", "restaurant_reservation.type.seating.accept"))
RIDE = ("uber_lyft.location.from.accept", "uber_lyft.location.to.accept")


def select(records: list, seed: int = 3401) -> tuple:
    """Match every ride pair on exact turn number. No dialogue or context pair repeats."""
    import random
    rng = random.Random(seed)
    buckets = {key: [x for x in records if x[0] == key] for key in sum((*OLD, *TRANSFER), RIDE)}
    for data in buckets.values():
        rng.shuffle(data)
    seen, turns = set(), set()

    def valid(x):
        return x[1] not in seen and x[2] not in turns

    def save(x):
        seen.add(x[1])
        turns.add(x[2])

    result = {}
    hist = sorted({len(x[3]) for k in RIDE for x in buckets[k] if len(x[3]) >= 4})
    grouped = {i: [[x for x in buckets[k] if len(x[3]) == i] for k in RIDE] for i in hist}
    # Scarce field/position combinations first. Prefer dialogues with just one usable role.
    counts = Counter(x[1] for row in grouped.values() for half in row for x in half)
    pairs = []
    for i in sorted(hist, key=lambda v: min(map(len, grouped[v]))):
        left, right = grouped[i]
        for side in (left, right):
            side.sort(key=lambda x: counts[x[1]])
        for a in left:
            if not valid(a):
                continue
            b = next((x for x in right if valid(x) and x[1] != a[1] and x[2] != a[2]), None)
            if b is not None:
                pairs.append((a, b))
                save(a)
                save(b)
    rng.shuffle(pairs)
    result["pairs"] = pairs
    for key in sorted((k for k in buckets if k not in RIDE), key=lambda k: len(buckets[k])):
        result[key] = []
        for row in buckets[key]:
            if valid(row):
                result[key].append(row)
                save(row)
    return result, {k: len(v) for k, v in result.items()}
