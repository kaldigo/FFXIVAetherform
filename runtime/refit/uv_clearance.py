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

    def classify(self, points, record=False):
        if not len(points):
            return np.empty(0),np.empty(0)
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
        if record and len(ids):
            self.review.append(np.column_stack((points[ids],distance[ids])))
        ids = ids[distance[ids]<10.]
        offset[ids] = (1-correction_weight(distance[ids]))*(distance[ids]+.14)
        gap[ids] = 0.
        return gap,offset

    def gap(self, points):
        return self.classify(points)[0]
