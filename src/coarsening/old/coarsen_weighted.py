from collections import defaultdict

def coarsen_weighted(edges):

    inc = defaultdict(list)   
    net_size = []
    for ei, e in enumerate(edges):
        net_size.append(len(e))
        for v in e:
            inc[v].append(ei)

    V = set().union(*edges) if edges else set()
    unmatched = set(V)
    order = sorted(V) 

    def best_unmatched_neighbor(v):

        scores = defaultdict(float)
        for ei in inc.get(v, []):
            sz = net_size[ei]
            if sz <= 1:
                continue
            w = 1.0 / (sz - 1)
            for u in edges[ei]:
                if u == v or u not in unmatched:
                    continue
                scores[u] += w
        if not scores:
            return None, 0.0

        best_u, best_w = None, -1.0
        for u, s in sorted(scores.items()):
            if s > best_w or (s == best_w and (best_u is None or u < best_u)):
                best_u, best_w = u, s
        return best_u, best_w

    groups = []
    for v in order:
        if v not in unmatched:
            continue
        unmatched.remove(v)
        mate, _ = best_unmatched_neighbor(v)
        if mate is not None:
            unmatched.remove(mate)
            groups.append({v, mate})
        else:
            groups.append({v})

    v2c = {}
    for cid, members in enumerate(groups):
        for v in members:
            v2c[v] = cid

    seen = set()
    coarse_edges = []
    for e in edges:
        ce = frozenset(v2c[v] for v in e if v in v2c)
        if len(ce) <= 1:
            continue
        if ce not in seen:
            seen.add(ce)
            coarse_edges.append(set(ce))

    return groups, coarse_edges

if __name__ == "__main__":
    E = [
        {'a','c','e'}, {'b','c','d'}, {'c','e','f'}, {'d','f'}, {'e','g'}, {'f','g','h'}
    ]
    groups, cE = coarsen_weighted(E)
    print("groups:", groups)
    print("coarse edges:", cE)