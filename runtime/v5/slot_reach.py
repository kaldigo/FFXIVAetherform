import numpy as np
from collections import defaultdict
from scipy.spatial import cKDTree
from slot_curve import welded
from slot_curve import curve


def candidates(r):
    live = np.flatnonzero(r["active"])
    g = welded(r["x"])
    raw = r["t"][live][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, first, n = np.unique(np.sort(g[raw], axis=1), axis=0, return_index=True, return_counts=True)
    return g, raw[first], edges, live[first // 3], n


def occupied(r):
    if not len(r["skin_t"]):
        return set()
    g = welded(np.vstack([r["x"], r["skin_x"]]))
    t = g[len(r["x"]) :][r["skin_t"]]
    return set(map(tuple, np.sort(t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)))


def closed_components(arcs, present):
    graph = defaultdict(set)
    for a, b in arcs:
        graph[a].add(b)
        graph[b].add(a)
    found = set()
    while graph:
        head = next(iter(graph))
        todo = [head]
        seen = {head}
        needed = set()
        for k in todo:
            for j in graph.pop(k):
                needed.add((min(j, k), max(j, k)))
                if j not in seen:
                    seen.add(j)
                    todo.append(j)
        if needed.issubset(present):
            found.update(needed)
    return found


def extended_curves(r, slot):
    from body_inputs import selected
    from slot_curve import EXTENDED

    g, raw, edges, orig, n = candidates(r)
    own = occupied(r)
    result = []
    kinds = {"_top": ("wrist", "waist"), "_dwn": ("ankle", "waist")}.get(slot, (slot,))
    if selected():
        kinds += tuple(k for k, (host, _) in EXTENDED.items() if host == slot)
    for kind in kinds:
        internal = kind in EXTENDED and slot in ("_top", "_dwn")
        points, arcs, af, paths, trunk = curve(kind)
        d, idx = cKDTree(points).query(r["x"])
        matches = {}
        for i in np.flatnonzero((d[edges].max(1) < 0.01) & (n <= 2)):
            # Even when a skin draw starts on this exact edge it may
            # disappear when another slot owns the lower band.
            if tuple(edges[i]) in own and not internal:
                continue
            pair = tuple(sorted(idx[edges[i]]))
            if pair in paths:
                matches[pair] = i
        full = closed_components(arcs, matches)
        for pair, i in matches.items():
            # Partial terminations can end on real sleeve skin. Do not
            # recruit half a cap from a couple of isolated coincident edges.
            if pair not in full and (n[i] != 1 or (sum(n[j] == 1 for j in matches.values()) < 3 and not own)):
                continue
            a, b = raw[i]
            result.append((kind, orig[i], a, b, paths[tuple(idx[[a, b]])]))
    return result


def fixed_before_subdivision(ref, slot):
    """Exclude native internal joins from free skin-edge subdivision."""
    from slot_curve import EXTENDED

    if slot not in ("_top", "_dwn"):
        return np.empty(0, int)
    anchors = [i for kind, _, a, b, _ in extended_curves(ref, slot) if kind in EXTENDED for i in (a, b)]
    return np.unique(np.asarray(anchors, int))


def inside_edges(z, g):
    t = g[z["t"][z["active"]]]
    edges = t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    graph = defaultdict(set)
    for a, b in edges:
        if a != b:
            graph[a].add(b)
            graph[b].add(a)
    return graph


def interior_route(x, graph, start, end, pins):
    # Require a short chain close to the straight source edge. Avoid walking
    # around the opening or through a neighbouring point on the same loop.
    if end in graph[start]:
        return [start, end]
    chord = x[end] - x[start]
    width = np.linalg.norm(chord)
    if width < 1.0e-5:
        return []
    axis = chord / width
    stack = [(start, [start], 0.0, 0.0)]
    answer = []
    best = 1.25 * width
    for a, route, cost, u in stack:
        if len(route) > 9:
            continue
        for c in sorted(graph[a]):
            if c != end and c in pins:
                continue
            edge = cost + np.linalg.norm(x[c] - x[a])
            if edge >= best:
                continue
            if c == end:
                answer = route + [c]
                best = edge
                continue
            v = (x[c] - x[start]) @ axis
            if not u < v < width or np.linalg.norm(x[c] - x[start] - v * axis) > 0.22 * width:
                continue
            stack.append((c, route + [c], edge, v))
    return answer


def extend(z, curves, plans):
    if all(s == "ok" for _, _, _, _, s in plans):
        return plans
    g = welded(z["x"])
    graph = inside_edges(z, g)
    pins = {g[z["sample"][j, z["sw"][j].argmax()]] for _, _, a, b, _ in curves for j in (a, b)}
    out = []
    for (kind, face, a, b, target), (k, f, path, chain, status) in zip(curves, plans, strict=True):
        if status == "lost edge":
            i, j = g[z["sample"][[a, b], z["sw"][[a, b]].argmax(1)]]
            extra = interior_route(z["x"], graph, i, j, pins)
            if 1 < len(extra) <= len(path):
                chain = extra
                status = "ok"
        out.append((kind, face, target, chain, status))
    return out
