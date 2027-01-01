"""Use fresh WOZ dialogue IDs after E33/E34. CC BY 4.0, see analysis/prism_real_source.md."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256

from experiments.harbor_real_source import OLD, TRANSFER, candidates, select
from experiments.prism_real_source import FINGERPRINT, download


def unused(raw: bytes) -> tuple:
    """Recreate previous allocations before sampling any new exchange."""
    if sha256(raw).hexdigest() != FINGERPRINT:
        raise ValueError("Source byte fingerprint")
    rows, past_ids, past_keys = candidates(raw)
    complete = [r for r in rows if len(r[3]) >= 4]
    old, _ = select(complete)
    previous = [r for fields in (*OLD, *TRANSFER) for key in fields for r in old[key][:48]]
    previous.extend(r for a, b in old['pairs'][:120] for r in (a, b))
    past_ids.update(r[1] for r in previous)
    past_keys.update(r[2] for r in previous)
    if len(past_ids) != 1776 or len(past_keys) != 1776:
        raise ValueError("Earlier allocation mismatch")
    return [r for r in complete if r[1] not in past_ids and r[2] not in past_keys], past_ids, past_keys


def audit(rows: list) -> None:
    """Counts for pre-study planning, no examples or user-level data."""
    buckets = defaultdict(list)
    for row in rows:
        buckets[row[0]].append(row)
    for k, items in sorted(buckets.items()):
        if len(items) < 15:
            continue
        print(k, len(items), len({r[1] for r in items}), len({r[2] for r in items}),
              len({r[1] for r in items if len(r[2][1].split()) <= 4}))


if __name__ == "__main__":
    audit(unused(download())[0])


FIELDS = (("movie_ticket.location.theater.accept", "movie_ticket.name.movie.accept"),
          ("auto_repair.name.store.accept", "auto_repair.reason.appt.accept"),
          ("uber_lyft.location.from.accept", "uber_lyft.location.to.accept"))


def allocate(rows: list) -> dict:
    """Use one exchange per dialogue. Prioritize subjects with a single role and scarce labels."""
    import random
    from collections import Counter
    rng = random.Random(3501)
    picked, chosen, exchanges = {}, set(), set()
    for fields in FIELDS:
        group = [r for r in rows if r[0] in fields]
        availability = Counter(r[1] for r in group)
        count = Counter(r[0] for r in group)
        rng.shuffle(group)
        for key in fields:
            picked[key] = []
        group.sort(key=lambda r: (availability[r[1]], count[r[0]]))
        for row in group:
            cap = 60 if fields == FIELDS[2] else 36
            if len(picked[row[0]]) < cap and row[1] not in chosen and row[2] not in exchanges:
                picked[row[0]].append(row)
                chosen.add(row[1])
                exchanges.add(row[2])
        for key in fields:
            rng.shuffle(picked[key])
    return picked


def auxiliary(raw: bytes) -> list:
    """E34 examinations in canonical semantic orientation, grouped by original student."""
    records = candidates(raw)[0]
    pairs = select([r for r in records if len(r[3]) >= 4])[0]['pairs']
    return [[row for pair in pairs[i+4:i+10] for row in pair] for i in range(0, 120, 10)]


def prepare(raw: bytes) -> tuple:
    """Group 12 independent students. No raw text is returned in the audit dictionary."""
    import numpy as np
    available, used, seen = unused(raw)
    groups = allocate(available)
    old_quiz = auxiliary(raw)
    ids, keys, prior_ids = set(), set(), set()
    rng = np.random.default_rng(3502)
    meta = dict(earlier=len(used), eligible=len(available), fresh_by_task=[0]*3,
                position_rule_hits=0, cue_spill=0, shuffled_unchanged=0,
                comparisons=0, short_answers=0, mixed_prefixes=0)
    digest = sha256()
    rows, labels, streams = [], [], []

    def add(r: tuple, j: int, reused: bool = False) -> int:
        key, uid, pair, history = r
        if (uid in used) != reused or (pair in seen) != reused:
            raise ValueError('Unplanned overlap')
        if uid in ids or pair in keys or uid in prior_ids:
            raise ValueError('Duplicate record')
        if reused:
            prior_ids.add(uid)
        else:
            ids.add(uid)
            keys.add(pair)
            meta['fresh_by_task'][j] += 1
        rows.append((j, history[-2][1], history[-1][1]))
        labels.append(FIELDS[j].index(key))
        digest.update(f'{uid}-{len(history)}-{key}'.encode())
        return len(rows)-1

    for i in range(12):
        course = []
        for j, fields in enumerate(FIELDS):
            train, quiz = [], []
            width = 5 if j == 2 else 3
            for field in fields:
                chosen = groups[field][width*i:width*(i+1)]
                if len(chosen) != width:
                    raise ValueError('Insufficient fresh coverage')
                for k, entry in enumerate(chosen):
                    key = add(entry, j)
                    (train if k < 2 else quiz).append(key)
                    if k >= 2 and j == 2:
                        meta['position_rule_hits'] += int((len(entry[3]) >= 6) == labels[key])
                        meta['short_answers'] += int(len(entry[2][1].split()) <= 4)
            course.append((rng.permutation(train), rng.permutation(quiz)))
        support, target = course[2]
        meta['mixed_prefixes'] += int(labels[support[0]] != labels[support[1]])
        extra = rng.permutation([add(r, 2, True) for r in old_quiz[i]])
        shuffled = []
        for j, alt in zip(target, np.roll(target, 1)):
            task, assistant, customer = rows[j]
            meta['shuffled_unchanged'] += int(assistant == rows[alt][1])
            meta['cue_spill'] += int(labels[j] == labels[alt])
            meta['comparisons'] += 1
            shuffled.append(len(rows))
            rows.append((task, rows[alt][1], customer))
            labels.append(labels[j])
        stream = course + [(extra, np.asarray(shuffled))]
        streams.append(stream)
        for batch in stream:
            for item in batch:
                digest.update(item.tobytes())
    order = np.concatenate([idx for course in streams for stage in course for idx in stage])
    if not np.array_equal(np.sort(order), np.arange(len(rows))):
        raise ValueError('Incomplete schedule')
    meta.update(fresh=len(ids), earlier_id_overlap=len(ids & used), earlier_pair_overlap=len(keys & seen),
                matched_reuse=len(prior_ids & used), split=digest.hexdigest())
    return rows, np.array(labels), streams, meta
