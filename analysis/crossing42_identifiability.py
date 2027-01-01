"""E42. Finite checks for the noiseless, hidden-sign model using integer masses."""
from collections import Counter
from itertools import product


def verify() -> dict:
    """Check exact recovery modulo the sign and one-answer accuracy on a simplex grid."""
    signs = (-1, 1)
    rows = list(product(signs, repeat=3))
    counts = {}
    for m in range(1, 5):
        identifiable = total = 0
        for queries in product(rows, repeat=m):
            columns = list(zip(*queries))
            observations = {tuple(s*x for x in col) for s in signs for col in columns}
            normalized = {tuple(col[0]*x for x in col[1:]) for col in columns}
            assert len(observations) == 2*len(normalized)
            assert (len(observations)==6) == (len(normalized)==3)
            identifiable += int(len(observations)==6)
            total += 1
        counts[m] = (identifiable,total)
    assert counts[1][0]==counts[2][0]==0 and counts[3][0]>0

    priors = [(i,j,10-i-j) for i in range(11) for j in range(11-i)]
    binary = pairs = 0
    for a,b in product(rows,repeat=2):
        gap = []
        for p in priors:
            events = Counter()
            for s in signs:
                for i,mass in enumerate(p):
                    events[s*a[i],s*b[i]] += mass
            correct = sum(max(events[y,z] for z in signs) for y in signs)
            bias = sum(p[i]*a[i]*b[i] for i in range(3))
            assert correct == 10+abs(bias)
            binary += 1
            gap.append(bias)
        for (p,r),(q,t) in product(zip(priors,gap),repeat=2):
            improvement = abs(r)+abs(t)-abs(r+t)
            assert improvement>=0 and (improvement>0)==(r*t<0)
            if (r>=0)!=(t>=0):
                assert abs(r) <= sum(abs(x-y) for x,y in zip(p,q))
            pairs += 1
    return dict(identified=counts, priors=len(priors), one_answer=binary, two_histories=pairs)


if __name__=='__main__':
    print(verify())
