"""Source skin coverage for automatic full fitting-skin clearance."""
import numpy as np
from scipy.spatial import cKDTree
from vanilla_clearance import VanillaSurface, closest_surface


def correction_weight(depth):
    return np.clip((10.0-depth)/5.0, 0., 1.)


class CoverageSurface(VanillaSurface):
    def __init__(self, triangles, uv, skin, skin_uv, full_reference=None, enclosure=None):
        super().__init__(triangles)
        self.full_reference = VanillaSurface(full_reference) if full_reference is not None else None
        self.enclosure = VanillaSurface(enclosure) if enclosure is not None else None
        self.uv = uv
        self.skin = skin
        self.skin_uv = skin_uv
        self.review = []
        self._stock_samples = None
        if len(skin):
            self.centres = skin_uv.mean(1)
            self.tree = cKDTree(self.centres)
            self.radius = np.linalg.norm(skin_uv-self.centres[:, None],axis=2).max()+1.e-6
            self.basis = np.linalg.pinv(skin_uv[:,1:]-skin_uv[:,:1])

    def covered(self, uv, hit):
        found = np.zeros(len(hit),bool)
        if not len(self.skin) or not len(hit):
            return found
        for start in range(0,len(hit),2048):
            groups = self.tree.query_ball_point(uv[start:start+2048],self.radius)
            i = start+np.repeat(np.arange(len(groups)),list(map(len,groups)))
            j = np.concatenate(groups).astype(int)
            if not len(i):
                continue
            ab = np.einsum('ni,nij->nj',uv[i]-self.skin_uv[j,0],self.basis[j])
            b = np.column_stack((1-ab.sum(1),ab))
            valid = b.min(1)>=-1.e-5
            i,j,b = i[valid],j[valid],b[valid]
            # UV islands can overlap. Require the same physical patch in stock space.
            q = np.einsum('ni,nij->nj',b,self.skin[j])
            match = np.linalg.norm(q-hit[i],axis=1)<=3.
            found[i[match]]=True
        return found

    def bridge_cutouts(self, points, faces):
        """Identify small islands of stock underwear hidden by continuous fabric."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        self.bridges = None
        if not len(faces) or self.full_reference is None:
            return
        vertices, indices = np.unique(faces, return_inverse=True)
        xyz = points[vertices]
        gap, _, depth = self._sample(xyz)
        # The skin rim is remote and only the other draw on the starter body
        # supports this exclusion. Keep real stock skin contacts unchanged.
        masked = np.isfinite(depth) & (gap <= -10.) & (depth > -gap*1.5)
        if not masked.any():
            return
        cells = indices.reshape(-1,3)
        edges, counts = np.unique(np.sort(cells[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0,return_counts=True)
        inside = edges[masked[edges].all(1)]
        graph = coo_matrix((np.ones(len(inside)),inside.T),shape=(len(vertices),)*2)
        _, labels = connected_components(graph,directed=False)
        boundary = np.unique(edges[counts==1])
        # Reject components touching a free edge or an authenticated skin exclusion.
        blocked = (gap<-.1) & ~masked
        forbidden = np.unique(labels[np.r_[boundary, edges[blocked[edges].any(1)].ravel()]])
        accepted = []
        for label in np.setdiff1d(labels[masked], forbidden):
            group = np.flatnonzero(labels==label)
            if np.ptp(xyz[group],axis=0).max()>45.:
                continue
            accepted.extend(group)
        if accepted:
            self.bridges = cKDTree(xyz[accepted])
            self._stock_samples = None

    def classify(self, points, record=False):
        if not len(points):
            return np.empty(0),np.empty(0)
        # The same vanilla face probes are queried by the ring fit, drape
        # and each subsequent audit. Cache exact XYZ rows for this garment
        # only. Never cache target-body or deformed clearance.
        points = np.ascontiguousarray(points)
        keys = points.view(np.dtype((np.void,points.dtype.itemsize*3))).ravel()
        cached = self._stock_samples
        if cached is None or points.dtype != cached[0]:
            gap,offset,review = self._sample(points)
        else:
            _,stock,values = cached
            index = np.minimum(np.searchsorted(stock,keys),len(stock)-1)
            missing = stock[index]!=keys
            gap,offset,review = values[:,index]
            if missing.any():
                gap[missing],offset[missing],review[missing] = self._sample(points[missing])
        if record:
            marked = np.isfinite(review)
            if marked.any():
                self.review.append(np.column_stack((points[marked],review[marked])))
        if len(keys)>=1024 and (cached is None or len(keys)>len(cached[1])):
            order = np.argsort(keys)
            self._stock_samples = points.dtype, keys[order], np.stack((gap,offset,review))[:,order]
        if getattr(self, 'bridges', None) is not None:
            check = np.flatnonzero(np.isfinite(review) & (gap <= -10.) & (review > -gap*1.5))
            if len(check):
                inside = check[self.bridges.query(points[check])[0] < 10.]
                gap[inside] = 0.
                offset[inside] = 0.
        return gap,offset

    def _sample(self,points):
        distance, f, b = closest_surface(points,self.triangles)
        hit = np.einsum('ni,nij->nj',b,self.triangles[f])
        gap = np.einsum('ni,ni->n',points-hit,self.normal[f])
        edge = ((b<1e-7)&self.open_edge[f]).any(1)
        vertex = ((b>1-1e-7)&self.open_vertex[f]).any(1)
        uncertain = (edge|vertex)&(distance**2>2*gap**2)
        gap[uncertain] = np.abs(gap[uncertain])
        # A cut in the skin can project an internal cap onto a distant rim.
        # Only resolve ambiguous torso/leg hits beyond the shallow repair zone.
        if self.full_reference is not None and self.enclosure is not None:
            check = np.flatnonzero(uncertain & (f < len(self.uv)) & (distance >= 10.))
            if len(check):
                stock_gap = self.full_reference.gap(points[check])
                deep = np.flatnonzero(stock_gap <= -10.)
                # Inward-facing lining on the complete reference can give a
                # negative sign outside the body. The mapped shell can veto
                # an exclusion, never establish vanilla penetration by itself.
                if len(deep):
                    inside = self.enclosure.gap(points[check[deep]]) < -.1
                    confirmed = deep[inside]
                    gap[check[confirmed]] = stock_gap[confirmed]
        offset = np.zeros_like(gap)
        # The appended vanilla hand/foot faces have no torso or leg UV chart.
        # Preserve real stock penetrations there, including internal cuff caps.
        ids = np.flatnonzero((gap < -.1) & (f < len(self.uv)))
        uv = np.einsum('ni,nij->nj',b[ids],self.uv[f[ids]])
        ids = ids[~self.covered(uv,hit[ids])]
        review = np.full(len(points),np.nan)
        review[ids] = distance[ids]
        ids = ids[distance[ids]<10.]
        offset[ids] = (1-correction_weight(distance[ids]))*(distance[ids]+.14)
        gap[ids] = 0.
        return gap,offset,review

    def gap(self, points):
        return self.classify(points)[0]
