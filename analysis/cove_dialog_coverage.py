"""Post-hoc feasibility only. Fresh argument labels after E36, no language-model calls."""
from __future__ import annotations

from collections import Counter
import random

from experiments.cove_dialog import DOMAINS, allocate, download, match, require, unused

OPTIONS = (
    ('auto_repair',('date.appt','time.appt'),('reason.appt',)),
    ('coffee_ordering',('size.drink',),('preference','type.milk','name.drink')),
    ('movie_ticket',('num.tickets','time.start'),
     ('name.movie','name.theater','location.theater','type.screening')),
    ('pizza_ordering',('size.pizza',),('type.topping','preference','name.pizza','type.crust')),
    ('restaurant_reservation',('num.guests','time.reservation'),
     ('name.restaurant','location.restaurant','type.seating')),
    ('uber_lyft',('time.pickup',),('location.from','location.to','type.ride')),
)


def coverage(raw: bytes) -> dict:
    """Before within-set uniqueness filtering. These are upper bounds, not sample counts."""
    from experiments.pier_real_shift import pairs
    rows, ids, seen = unused(raw)
    previous = [r for part in allocate(rows).values() for r in part]
    previous += [r for pair in pairs(raw)[:32] for r in pair]
    ids.update(r[1] for r in previous)
    seen.update(r[2] for r in previous)
    groups = match([r for r in rows if r[1] not in ids and r[2] not in seen])
    rng = random.Random(3601)
    for d in DOMAINS:
        rng.shuffle(groups[d])
        selected = [r for pair in groups[d][:70] for r in pair]
        ids.update(r[1] for r in selected)
        seen.update(r[2] for r in selected)
    require(len(ids)==len(seen)==2804,'prior exclusions')
    remaining = [r for r in rows if r[1] not in ids and r[2] not in seen
                 and not r[0].endswith(('.accept','.reject'))]
    result = {}
    for domain,one,two in OPTIONS:
        x,y = [Counter(len(r[3]) for r in remaining
                       if r[0] in {domain+'.'+field for field in side})
               for side in (one,two)]
        result[domain] = (sum((x&y).values()),sum(x.values()),sum(y.values()))
    return result


if __name__=='__main__':
    for name,counts in coverage(download()).items():
        print(name,*counts)
