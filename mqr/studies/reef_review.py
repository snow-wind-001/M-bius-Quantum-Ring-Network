"""Feasibility of all accepted binary receipts, including unresolved instructions."""
from mqr.studies.dune_agent import H, T, INV


def feasible(student, limit: int=20000) -> bool:
    """Solve the finite word x undirected-edge constraint problem. Stop closed on overload."""
    allowed = {}
    for (u,v,key),mask in student.partial.items():
        a,b = sorted((u,v))
        edge = a,b
        g = student.shortcuts.get(edge,student.maps.get(a,{}).get(b))
        h = student.words.get(key)
        values = {(i,k if u==a else INV[k]) for i in range(4) for k in range(8)
                  if mask & H[i] & T[k] and (h is None or i==h)}
        if g is not None:
            values = {(i,j) for i,j in values if j==g}
        allowed.setdefault((edge,key),values.copy()).intersection_update(values)
    # Choose only edge variables. Independent cue choices become unary after these are bound.
    pending = [{}]
    while pending:
        if limit<=0:
            raise ValueError('待核验约束过多，本课尚未保存。请先确认已有未决关系。')
        limit -= 1
        domains = pending.pop()
        changed = True
        while changed:
            changed = False
            for (edge,key),pairs in allowed.items():
                g = domains.get(edge,set(range(8)))
                h = domains.get(key,set(range(4)))
                valid = [(i,j) for i,j in pairs if i in h and j in g]
                if not valid:
                    break
                left,right = {i for i,_ in valid},{j for _,j in valid}
                changed |= left!=h or right!=g
                domains[key],domains[edge] = left,right
            else:
                continue
            break
        else:
            # A fully rectangular constraint follows from the two variable domains alone.
            choices = {e for (e,k),pairs in allowed.items()
                       if any((i,j) not in pairs for i in domains[k] for j in domains[e])}
            if not choices:
                return True
            e = min(choices,key=lambda k:(len(domains[k]),k))
            for j in sorted(domains[e],reverse=True):
                pending.append({**domains,e:{j}})
    return False
