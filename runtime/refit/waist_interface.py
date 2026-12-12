"""Shared AF waist boundary. All geometry is in millimetres, before adaptive refinement."""
from collections import defaultdict
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree


def weld(x, tolerance=.01):
    tree = cKDTree(x)
    return np.array([min(group) for group in tree.query_ball_tree(tree, tolerance)])


def boundary(t, ids):
    edges = ids[t[:, [[0, 1], [1, 2], [2, 0]]]].reshape(-1, 2)
    unique, first, count = np.unique(np.sort(edges, axis=1), axis=0,
                                     return_index=True, return_counts=True)
    keep = (count == 1) & (unique[:, 0] != unique[:, 1])
    return unique[keep], first[keep]


@dataclass
class Split:
    triangles: np.ndarray
    parent: np.ndarray
    inserts: list
    pins: dict
    protected: list

    def interpolate(self, values):
        """Extend continuous source attributes independently on each UV island."""
        if not self.inserts:
            return values
        extra = [values[a] + (values[b] - values[a]) * f for a, b, f in self.inserts]
        return np.concatenate([values, extra])

    def constrain(self, fitted, waist):
        """Apply to the expanded mesh. Pins must remain fixed in subsequent solves."""
        for i, k in self.pins.items():
            fitted[i] = waist.positions[k]


class Waist:
    def __init__(self, native, reference=None):
        slots = [native['_top'], native['_dwn']]
        xyz = np.array([v['position'] for slot in slots for v in slot['vertices']]) * 1000
        ids = weld(xyz)
        def outline(slot, offset):
            rows = slot['vertices']
            lookup = {v['vertex']: i for i, v in enumerate(rows)}
            t = np.array([lookup[i] for i in slot['indices']]).reshape(-1, 3)
            edges, _ = boundary(t, ids[offset:offset + len(rows)])
            return set(map(tuple, edges)), {ids[offset+i]: v for i, v in enumerate(rows)}

        top, upper = outline(slots[0], 0)
        bottom, lower = outline(slots[1], len(slots[0]['vertices']))
        graph = defaultdict(set)
        for a, b in top & bottom:
            graph[a].add(b)
            graph[b].add(a)
        keys = sorted(graph)
        self.rows = [upper[k] for k in keys]
        corners = {}
        for i, vertex in enumerate(slots[0]['indices']):
            corners.setdefault(vertex, (i//3, i%3))
        self.addresses = [corners[r['vertex']] for r in self.rows]
        self.positions = np.array([r['position'] for r in self.rows]) * 1000
        self.anchors, ends = np.unique(np.array(native['sourceInterfaces']).reshape(-1, 3),
                                       axis=0, return_inverse=True)
        # Render triangle order survives body morphs. Match the vanilla anchors
        # in reference space, keeping selected rows for positions, normals and weights.
        self.reference = self.positions
        if reference is not None:
            top = reference["triangles"][reference["group"] == "top"]
            if len(top)*3 != len(slots[0]["indices"]):
                raise ValueError("AF waist reference topology mismatch")
            face, corner = np.asarray(self.addresses, dtype=int).reshape(-1, 2).T
            self.reference = reference["sourcePosition"][top[face, corner]]
        distance, index = cKDTree(self.reference).query(self.anchors)
        if max(distance) > .01 or len(set(index)) != len(index):
            raise ValueError('Vanilla waist corners do not map uniquely to AF')
        anchors = {keys[k]: i for i, k in enumerate(index)}
        expected = {tuple(sorted(pair)) for pair in ends.reshape(-1, 2)}
        self.paths = {}
        for start, i in anchors.items():
            for nxt in graph[start]:
                path = [start, nxt]
                while path[-1] not in anchors:
                    choices = graph[path[-1]] - {path[-2]}
                    if len(choices) != 1 or len(path) > len(keys):
                        raise ValueError('Ambiguous AF waist')
                    path.append(next(iter(choices)))
                j = anchors[path[-1]]
                if (i, j) in self.paths or tuple(sorted((i, j))) not in expected:
                    raise ValueError('Unexpected AF waist connection')
                if any(upper[k]['weights'] != lower[k]['weights'] for k in path):
                    raise ValueError('Inconsistent AF waist weights')
                self.paths[i, j] = [keys.index(k) for k in path]
        if len(self.paths) != 2 * len(expected):
            raise ValueError('Incomplete AF waist')

    def split(self, x, t, tolerance=.01):
        """Only split exposed original edges. Internal coincident edges are not joins."""
        dist, corner = cKDTree(self.anchors).query(x)
        edits, pins, protected, inserts = {}, {}, [], []
        if np.count_nonzero(dist <= tolerance) >= 2:
            _, candidates = boundary(t, weld(x))
            for e in candidates:
                face, offset = divmod(e, 3)
                a, b, c = np.roll(t[face], -offset)
                if max(dist[a], dist[b]) > tolerance:
                    continue
                route = self.paths.get((corner[a], corner[b]))
                if route is None:
                    continue
                if face in edits:
                    raise ValueError('Multiple waist edges in one face')
                lengths = np.linalg.norm(np.diff(self.reference[route], axis=0), axis=1)
                chain = [a]
                for fraction in np.cumsum(lengths)[:-1] / lengths.sum():
                    chain.append(len(x) + len(inserts))
                    inserts.append((a, b, fraction))
                chain.append(b)
                pins.update(zip(chain, route))
                segments = list(zip(chain, chain[1:]))
                protected.extend(segments)
                edits[face] = [(p, q, c) for p, q in segments]
        if not edits:
            return Split(t, np.arange(len(t)), [], {}, [])
        counts = np.ones(len(t), dtype=int)
        for face, triangles in edits.items():
            counts[face] = len(triangles)
        parents = np.repeat(np.arange(len(t)), counts)
        faces = t[parents].astype(np.int64)
        stops = counts.cumsum()
        for face, triangles in edits.items():
            faces[stops[face]-len(triangles):stops[face]] = triangles
        return Split(faces, parents, inserts, pins, protected)

    def initialize(self, vertices, triangles):
        split = self.split(vertices, triangles)
        self.split_mesh = split
        self.ids = np.array(list(split.pins), dtype=int)
        self.targets = np.array(list(split.pins.values()), dtype=int)
        self.fixed = self.positions[self.targets]
        self.segments = np.asarray(split.protected, dtype=int).reshape(-1, 2)
        return split

    def check(self, triangles):
        if not len(self.ids):
            return
        edges = triangles[:, [[0,1],[1,2],[2,0]]].reshape(-1,2)
        edges = edges[np.isin(edges, self.ids).all(axis=1)]
        actual = set(map(tuple, np.sort(edges, axis=1)))
        if not all(tuple(sorted(e)) in actual for e in self.segments):
            raise ValueError('Waist boundary changed during refinement')

    def project(self, position):
        position[self.ids] = self.fixed

    def driver(self, active=None):
        if not len(self.ids):
            return None
        if active is None:
            return self.ids, self.fixed
        mask = np.isin(active, self.ids)
        lookup = dict(zip(self.ids, self.fixed))
        return np.flatnonzero(mask), np.asarray([lookup[i] for i in active[mask]]).reshape(-1,3)

    def export(self):
        return {str(int(i)): (*self.addresses[k], self.rows[k]["normal"]) for i,k in zip(self.ids,self.targets)}


def split_control(split, vertices, triangles):
    """Keep each child corner on its native triangle even across a UV cut."""
    bary = np.broadcast_to(np.eye(3), (len(split.parent),3,3)).copy()
    changed = np.flatnonzero(np.any(split.triangles != triangles[split.parent],axis=1))
    for row in changed:
        a = triangles[split.parent[row]]
        for j, v in enumerate(split.triangles[row]):
            if v < len(vertices):
                bary[row,j] = a == v
            else:
                p,q,f = split.inserts[v-len(vertices)]
                bary[row,j] = (a == p)*(1-f) + (a == q)*f
    return split.interpolate(vertices), split.triangles, split.parent, bary


def load_waist(config):
    from pathlib import Path
    import json
    path = Path(config['bodyAtlas']).with_name('native-bodies.json')
    if not path.is_file():
        return None
    native = json.loads(path.read_text(encoding='utf-8-sig'))
    if not native.get('sourceInterfaces'):
        return None
    with np.load(config["finalDensityReference"]) as reference:
        return Waist(native, reference)
