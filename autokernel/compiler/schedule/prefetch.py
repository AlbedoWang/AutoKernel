"""Place layer prefetches around first use on the scheduled resources."""
from bisect import insort
from collections import defaultdict

from autokernel.compiler.cost import Node, schedule


def _fill_gaps(nodes, deps, active, loads, acquire=None):
    """Place independent lookahead copies in free intervals of both sender and receiver."""
    ids = sorted(active)
    local = {k: i for i, k in enumerate(ids)}
    def node(k):
        n = nodes[k]
        return Node(n["name"], n["kind"], tuple(map(tuple, n["res"])), tuple(n["order"]),
                    n["tasks"], {local[p] for p in deps[k]}, n["dur"])

    work = [node(k) for k in ids]
    schedule(work)
    calendar = defaultdict(list)
    starts = {k: n.start for k, n in zip(ids, work)}
    for n in work:
        for r in n.res:
            calendar[r].append((n.start, n.finish))
    for times in calendar.values():
        times.sort()
    current = {}
    if acquire is not None:
        deadlines = {}
        for u in ids:
            for p in acquire[u]:
                deadlines[p] = min(deadlines.get(p, starts[u]), starts[u])
        # Fit the incoming transfers backwards from first use. Negative starts represent cold startup.
        for p in sorted(deadlines, key=lambda k: (deadlines[k], nodes[k]["order"]), reverse=True):
            n = node(p)
            end = deadlines[p]
            for lo, hi in sorted((iv for r in n.res for iv in calendar[r]), key=lambda iv: iv[1], reverse=True):
                if hi <= end - n.dur:
                    break
                if lo < end:
                    end = lo
            current[p] = end - n.dur
            for r in n.res:
                insort(calendar[r], (current[p], end))
    horizon = max(n.finish for n in work)
    for k in sorted(loads, key=lambda k: (-nodes[k]["dur"], nodes[k]["order"])):
        n = node(k)
        at = max(0., current[k] + n.dur) if k in current else 0.
        holes = []
        for lo, hi in sorted(iv for r in n.res for iv in calendar[r]):
            if at + n.dur <= min(lo,horizon):
                holes.append((at,min(lo,horizon)))
            at = max(at,hi)
        if at + n.dur <= horizon:
            holes.append((at,horizon))
        if holes:
            at = max(holes, key=lambda pair: (pair[1] - pair[0], pair[0]))[0]
        starts[k] = at
        for r in n.res:
            insort(calendar[r], (at, at + n.dur))
    return starts, current


def _frontier(nodes, phase, deps):
    """Incoming data needed to start each compute queue. Leave later readers in their own windows."""
    urgent = set()
    seen = set()
    for k in sorted(phase,key=lambda k:nodes[k]["order"]):
        for r in nodes[k]["res"]:
            if r[0]!="compute" or (phase[k],r[1]) in seen:
                continue
            seen.add((phase[k],r[1]))
            todo=list(deps[k])
            while todo:
                p=todo.pop()
                if p in urgent:
                    continue
                urgent.add(p)
                todo.extend(deps[p])
    return urgent


def _first_use(nodes,active,acquire,current):
    """The initial negative-time wave has no intra-phase work. Place current copies in reader order."""
    release={}
    for k in sorted(active,key=lambda k:nodes[k]["order"]):
        for p in acquire[k]:
            release.setdefault(p,nodes[k]["order"])
    early=[k for k,t in current.items() if t<0.]
    end=defaultdict(float)
    times={}
    for k in sorted(early,key=lambda k:(release[k],nodes[k]["order"])):
        resources=list(map(tuple,nodes[k]["res"]))
        times[k]=max(end[r] for r in resources)
        for r in resources:
            end[r]=times[k]+nodes[k]["dur"]
    width=max(end.values(),default=0.)
    return {**current,**{k:t-width for k,t in times.items()}}
