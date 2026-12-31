from functools import lru_cache
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
from pathlib import Path


def welded(x, tol=0.01):
    near = cKDTree(x).query_ball_point(x, tol)
    return np.array([min(i) for i in near])


def perimeter(t, g):
    ed = g[t[:, [[0, 1], [1, 2], [2, 0]]]].reshape(-1, 2)
    k, idx, count = np.unique(np.sort(ed, 1), axis=0, return_counts=True, return_index=True)
    keep = (count == 1) & (k[:, 0] != k[:, 1])
    return k[keep], idx[keep]


def common(x, t, y, v, tol=0.01):
    weld = welded(np.vstack([x, y]), tol)
    p = perimeter(t, weld)[0]
    q = perimeter(v + len(x), weld)[0]
    edges = np.asarray(sorted(set(map(tuple, p)) & set(map(tuple, q))), int)
    if not len(edges):
        raise ValueError("No shared slot outline")
    return edges


def stock(slot):
    from independent import bank, req
    from body_inputs import selected

    inputs = selected()
    live = [m for m in bank.mesh(Path(inputs["stock"][slot])) if m.skin]
    t = []
    x = []
    start = 0
    for m in live:
        t.append(m.t + start)
        x.append(m.x)
        start += len(m.x)
    return np.vstack(x), np.vstack(t)


def template(k):
    from body_inputs import selected

    cfg = selected()
    if k in ("wrist", "ankle"):
        with np.load(cfg["ends"]["_glv" if k == "wrist" else "_sho"]) as d:
            return d["positions"], d["triangles"]
    with np.load(Path(cfg["body"]) / "fitting.npz") as f, np.load(Path(cfg["body"]) / "atlas.npz") as d:
        return f["positions"], f["triangles"][d["bodyRegion"] == k]


def routes(edges, root):
    graph = defaultdict(set)
    for a, b in edges:
        graph[a].add(b)
        graph[b].add(a)
    if any(len(v) != 2 for v in graph.values()):
        raise ValueError("Slot is not a loop")
    paths = {}
    for a, i in root.items():
        for second in graph[a]:
            path = [a, second]
            while path[-1] not in root:
                if len(path) > len(graph):
                    raise ValueError("No matching boundary vertex")
                (only,) = graph[path[-1]] - {path[-2]}
                path.append(only)
            j = root[path[-1]]
            if (i, j) in paths or i == j:
                raise ValueError("Repeated arc")
            paths[i, j] = np.asarray(path)
    return paths


EXTENDED = {"forearm": ("_top", 2), "upper_arm": ("_top", 1), "calf": ("_dwn", 2), "thigh": ("_dwn", 1)}


def cut_name(e):
    """A hand or foot mesh can itself have an edge sewn to the host."""
    if e["slot"] not in ("_glv", "_sho"):
        return e["slot"]
    from terminal_input import coverage

    choices = {"_glv": ("wrist", "forearm", "upper_arm"), "_sho": ("ankle", "calf", "thigh")}
    return choices[e["slot"]][coverage(e)]


@lru_cache(maxsize=2)
def bands(w, host):
    """Read the native sleeve/leg ownership from the selected stock skin."""
    import json
    from body_inputs import selected, decode
    from af_bands import labels, sample

    path = selected(w)["stock"][host]
    snapshot = json.loads(Path(path).read_bytes())
    skin = next(m for m in decode(path) if m["skin"])
    draw = snapshot["levels"][0]["meshes"][skin["mesh"]]
    table = snapshot["tables"]
    flags = [1 << table["Attributes"].index(k) for k in labels[host]]
    first = draw["subMeshStart"]
    groups = np.full(len(skin["triangles"]), -1, int)
    for span in table["SubMeshes"][first : first + draw["subMeshCount"]]:
        start = (span["IndexOffset"] - draw["startIndex"]) // 3
        end = start + span["IndexCount"] // 3
        if not 0 <= start <= end <= len(groups):
            raise ValueError("Invalid stock skin range")
        groups[start:end] = next((i + 1 for i, flag in enumerate(flags) if span["AttributeMask"] & flag), 0)
    if (groups < 0).any():
        raise ValueError("Incomplete stock visibility")
    return dict(x=skin["positions"], t=skin["triangles"], band=groups), sample(w, host)


def cut_target(e, b):
    name = cut_name(e)
    host = name in ("_top", "_dwn")
    if not host and name not in EXTENDED:
        return b
    from independent import racepos

    _, q = bands(e["profile"], name if host else EXTENDED[name][0])
    mass = q["w"].astype(float) / 255.0
    x = racepos(q["x"], mass, list(q["names"]))
    if not host:
        return dict(q, w=mass, x=x)
    # A host can end directly at a stock elbow/knee edge AND at the
    # waist. Keep both address spaces available to the same attachment
    # solve without changing the fitting surface queried by the solver.
    if not np.array_equal(b["names"][:len(q["names"])], q["names"]):
        raise ValueError("Different fitting and boundary palettes")
    if len(b["names"]) > len(q["names"]):
        # Terminal influences follow the trunk palette in a combined bank.
        mass = np.pad(mass, ((0, 0), (0, len(b["names"]) - len(q["names"]))))
    return dict(x=np.vstack((b["x"], x)), w=np.vstack((b["w"], mass)), names=b["names"], cutStart=len(b["x"]))


@lru_cache(maxsize=7)
def curve(kind):
    from body_inputs import selected

    slots = {
        "wrist": ("_top", "_glv", "top", "wrist"),
        "ankle": ("_dwn", "_sho", "legs", "ankle"),
        "waist": ("_top", "_dwn", "top", "legs"),
    }
    if kind in EXTENDED:
        slot, level = EXTENDED[kind]
        src, dst = bands(selected()["profile"], slot)

        def boundary(q):
            t = q["t"]
            part = q["band"] < level
            return common(q["x"], t[part], q["x"], t[~part], 0.0003)

        x, stock_ring = src["x"], boundary(src)
        rx, target = dst["x"], boundary(dst)
    else:
        first, last, u, v = slots[kind]
        x, t = stock(first)
        stock_ring = common(x, t, *stock(last))
        rx, rt = template(u)
        target = common(rx, rt, *template(v))
    idx, edges = np.unique(stock_ring, return_inverse=True)
    xy = x[idx]
    edges = edges.reshape(-1, 2)
    trunk = np.unique(target)
    if selected():
        anchors = ordered_correspondence(xy, edges, rx, target)
        paths = routes(target, dict(zip(anchors, range(len(idx)))))
        if len(paths) != 2 * len(edges) or any(tuple(k) not in paths for k in edges):
            raise ValueError("Incompatible slot connectivity")
        return xy, edges, anchors, paths, trunk
    gap, corner = cKDTree(rx[trunk]).query(xy)
    if gap.max() > 4.0 or len(np.unique(corner)) != len(idx):
        raise ValueError(("Ambiguous AF boundary", kind, gap.max()))
    anchors = trunk[corner]
    paths = routes(target, dict(zip(anchors, range(len(idx)))))
    if len(paths) != 2 * len(edges) or any(tuple(k) not in paths for k in edges):
        raise ValueError("Incompatible slot connectivity")
    return xy, edges, anchors, paths, trunk


def ordered_correspondence(source, edges, x, goal):
    """Find a monotone injection for each socket, including asymmetric UV splits.

    A nearest neighbour per vertex fails when the AF socket is narrower
    than vanilla or is shifted along the arm. Compare normalized contours
    on each side, preserving the order and identity of every source edge.
    """

    def loops(segments):
        graph = defaultdict(set)
        for a, b in segments:
            graph[a].add(b)
            graph[b].add(a)
        if any(len(v) != 2 for v in graph.values()):
            raise ValueError("Branched slot contour")
        seen = set()
        for start in sorted(graph):
            if start in seen:
                continue
            chain = [start]
            while True:
                options = graph[chain[-1]] - set(chain)
                if not options:
                    break
                chain.append(min(options))
            seen.update(chain)
            yield np.array(chain, int)

    def normalize(p):
        q = p - p.mean(0)
        return q / np.linalg.norm(q, axis=1).mean().clip(1.0e-8)

    result = np.full(len(source), -1, int)
    outlets = list(loops(goal))
    for ring in loops(edges):
        u = source[ring]
        if not outlets:
            raise ValueError("Missing destination contour")
        best = min(range(len(outlets)), key=lambda j: np.linalg.norm(x[outlets[j]].mean(0) - u.mean(0)))
        dest = outlets.pop(best)
        a, b = len(ring), len(dest)
        if b < a:
            raise ValueError("AF contour needs more stations")
        cost = np.linalg.norm(normalize(u)[:, None] - normalize(x[dest])[None], axis=2) ** 2
        score = np.inf
        for sign in (-1, 1):
            for begin in range(b):
                order = (np.arange(b) * sign + begin) % b
                field = cost[:, order].copy()
                field[0, 1:] = np.inf
                for i in range(1, a):
                    field[i, 1:] += np.minimum.accumulate(field[i - 1, :-1])
                    field[i, 0] = np.inf
                if field[-1].min() >= score:
                    continue
                score = field[-1].min()
                j = b
                for i in reversed(range(a)):
                    j = field[i, :j].argmin()
                    result[ring[i]] = dest[order[j]]
    if outlets or np.any(result < 0) or len(np.unique(result)) != len(result):
        raise ValueError("Ambiguous slot correspondence")
    return result


def active_edges(r):
    t = r["t"][r["active"]]
    g = welded(r["x"])
    e, where = perimeter(t, g)
    live = np.flatnonzero(r["active"])
    return e, live[where // 3], where % 3, g


def source_curves(r, slot):
    from slot_reach import extended_curves

    return extended_curves(r, slot)


def itinerary(z, r, curves):
    if not len(curves):
        return []
    arcs, owner, step, g = active_edges(z)
    parent = z["parent"][z["source"][owner]]
    outline = defaultdict(list)
    for a, b in arcs:
        outline[a].append(b)
        outline[b].append(a)
    anchors = np.unique([p for _, _, a, b, _ in curves for p in (a, b)])
    pinned = set(g[z["sample"][anchors, z["sw"][anchors].argmax(1)]])
    answer = []
    for kind, origin, u, v, path in curves:
        if z["sw"][[u, v]].max(1).min() < 0.99999:
            answer.append((kind, origin, path, [], "lost endpoint"))
            continue
        start, end = g[z["sample"][[u, v], z["sw"][[u, v]].argmax(1)]]
        forward = defaultdict(list)
        for a, b in arcs[parent == origin]:
            forward[a].append(b)
            forward[b].append(a)
        # An isolated triangular patch can have several boundary edges.
        # Follow the shortest edge path carrying the original endpoints.
        chain = []
        for bank in (forward, outline):
            # The AF inlay can move the address of an intermediate segment
            # to an adjacent parent. Only accept a short, unambiguous run.
            routes = [[start]]
            seen = {start}
            chord = np.linalg.norm(z["x"][end] - z["x"][start])
            for tried in routes:
                if tried[-1] == end:
                    chain = tried
                    break
                for other in bank[tried[-1]]:
                    if other in seen or (other in pinned and other != end):
                        continue
                    points = z["x"][tried + [other]]
                    distance = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
                    if distance < 1.3 * chord + 0.02:
                        seen.add(other)
                        routes.append(tried + [other])
            if chain:
                break
        status = "ok"
        if len(chain) < 2:
            status = "lost edge"
        elif len(chain) > len(path):
            status = "extra cuts"
        answer.append((kind, origin, path, chain, status))
    from slot_reach import extend

    return extend(z, curves, answer)
