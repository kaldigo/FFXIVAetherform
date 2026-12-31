import numpy as np
from collections import defaultdict


def classify(x, t, w):
    """Use welded physical faces for construction, retaining all source face addresses."""
    points, inverse = np.unique(x.round(3), axis=0, return_inverse=True)
    weld = inverse.ravel()[t]
    faces, source, counts = np.unique(np.sort(weld, axis=1), axis=0, return_inverse=True, return_counts=True)
    source = source.ravel()
    neighbors = defaultdict(list)
    for i, (a, b, c) in enumerate(faces):
        for e in [(a, b), (a, c), (b, c)]:
            neighbors[e].append(i)
    result = []
    for double in (False, True):
        todo = set(np.flatnonzero((counts > 1) == double))
        while todo:
            component = set()
            stack = [todo.pop()]
            boundary = set()
            while stack:
                i = stack.pop()
                component.add(i)
                a, b, c = faces[i]
                for e in [(a, b), (a, c), (b, c)]:
                    linked = neighbors[e]
                    if len(linked) != 2 or any((counts[j] > 1) != double for j in linked):
                        boundary.add(e)
                        continue
                    for j in linked:
                        if j in todo:
                            todo.remove(j)
                            stack.append(j)
            if len(component) < 4:
                continue
            ids = np.flatnonzero(np.isin(source, list(component)))
            verts = np.unique(t[ids])
            weights = w[verts]
            spread = 0.5 * abs(weights - weights.mean(0)).sum(1).max()
            if not boundary and not double and spread <= 1 / 255:
                result.append(dict(kind="rigid-shell", faces=ids.tolist()))
            elif double:
                free = [e for e in boundary if len(neighbors[e]) == 1]
                roots = [e for e in boundary if len(neighbors[e]) >= 2]
                if len(free) < 2 or len(roots) < 2:
                    continue

                def original(edges):
                    return verts[np.isin(inverse.ravel()[verts], np.unique(edges))].tolist()

                result.append(
                    dict(
                        kind="seam-supported",
                        faces=ids.tolist(),
                        rootVertices=original(roots),
                        freeVertices=original(free),
                    )
                )
    return result
