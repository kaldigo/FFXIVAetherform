"""Keep source addresses and the original movement hierarchy across the writer."""
from pathlib import Path

import numpy as np


class MovementLinks:
    def __init__(self, path, triangles, labels, source, fixed, relationships):
        self.path = Path(path).with_name("skirt_links.npz")
        self.rows = []
        self.roles = []
        self.source = source
        self.fixed = fixed
        self.triangles = triangles
        self.labels = labels
        self.pairs = [(p["host_sheet"], p["follower_sheet"]) for p in relationships.active]
        self.rejected = {frozenset((p["host_sheet"], p["follower_sheet"]))
                         for p in relationships.candidates or ()} - set(map(frozenset, self.pairs))

    def add(self, child, host, paired, ids, target, distance, face, bary, x):
        # A waistband can be the support of a whole skirt with contact only
        # at the seam. It does not drive the hanging portion.
        own = self.triangles[np.isin(self.labels, child)]
        section = np.ptp(x[ids, 1])
        height = np.ptp(x[target, 1])
        close = np.mean(distance <= 10)
        rejected = any(frozenset((i, j)) in self.rejected for i in child for j in host)
        if paired:
            kind = "lining"
        elif close < .2 or (height < .5 * section and close < .5):
            kind = "support"
        elif close >= .75 and not rejected:
            # Require broad, parallel coverage. A decoration touching its
            # carrier at a few points keeps its own movement.
            def normals(t):
                a, b, c = x[t].transpose(1, 0, 2)
                n = np.cross(b - a, c - a)
                return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.e-10)
            at_corner = np.searchsorted(ids, own)
            alignment = np.einsum("ij,ikj->ik", normals(own), normals(target)[face[at_corner]])
            coverage = np.mean((np.abs(alignment) > .5) & (distance[at_corner] < 10))
            kind = "lining" if coverage >= .7 and (alignment.mean() < -.5 or section >= .25 * height) else "attachment"
        else:
            kind = "attachment"
        self.roles.append(dict(child=child, host=host, kind=kind, close=float(close)))
        if kind == "support":
            return
        # The original movement graph is acyclic. Preserve the order even
        # when a dependent sheet appears before its support in the file.
        take = (distance < 30) & ~self.fixed[ids] & ~np.isin(ids, target)
        self.rows.append((child, host, ids[take], target[face[take]], bary[take], distance[take], kind))

    def save(self):
        pending = self.rows.copy()
        ordered = []
        while pending:
            children = {i for r in pending for i in r[0]}
            ready = [r for r in pending if children.isdisjoint(r[1])]
            if not ready:
                raise ValueError("Cyclic garment movement supports")
            ordered.extend(ready)
            pending = [r for r in pending if not children.isdisjoint(r[1])]
        # A panel pair may also be a single alias group. Keep its shared
        # influence in pairs, but do not turn its parent into a lining.
        assembly = {i for row in ordered if row[6] == "lining"
                    for i in row[0] + row[1]}
        transfers = []
        for row in ordered:
            if row[6] == "lining" or not assembly.isdisjoint(row[1]):
                transfers.append(row)
                assembly.update(row[0])
        ordered = transfers

        def join(col, shape, dtype):
            return np.concatenate([r[col] for r in ordered]) if ordered else np.empty(shape, dtype)
        # Detect reverse facings on the native panels. The movement hierarchy
        # may have routed the thin facing through a different parent.
        self.facings = []
        if self.pairs and ordered:
            from compare_af_bases import closest_surface
            linked = np.zeros(len(self.source),bool)
            for row in ordered:
                if row[6] == "lining":
                    linked[row[2]] = True
            for a,b in self.pairs:
                if a == b:
                    continue
                for label in np.unique(self.labels):
                    if label < 0 or label in (a,b):
                        continue
                    part = np.unique(self.triangles[self.labels == label])
                    if linked[part].mean() < .5:
                        continue
                    candidates = []
                    for carrier in (a,b):
                        target = self.triangles[self.labels == carrier]
                        if len(target) < 2 or len(part) >= len(np.unique(target)):
                            continue
                        d = closest_surface(self.source[part],self.source[target])[0]
                        if np.median(d) <= .02 and np.quantile(d,.9) <= .25:
                            candidates.append((np.median(d),carrier))
                    if candidates:
                        self.facings.append((a,b,label,min(candidates)[1]))
        np.savez(self.path, facings=np.asarray(self.facings,int).reshape(-1,4), source=self.source, fixed=self.fixed, labels=self.labels,
                 pairs=np.asarray(self.pairs, int).reshape(-1, 2),
                 ends=np.cumsum([len(r[2]) for r in ordered], dtype=int),
                 lining=np.asarray([r[6] == "lining" for r in ordered], bool),
                 child=join(2, 0, int), host=join(3, (0, 3), int),
                 bary=join(4, (0, 3), float), distance=join(5, 0, float))
        return self.roles
