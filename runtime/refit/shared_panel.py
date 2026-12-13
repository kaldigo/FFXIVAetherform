"""Experimental shared motion for one automatically paired drape assembly."""
import numpy as np
from scipy.spatial import cKDTree
from v4_shared_drape import find_pairs




def smooth(x):
    x=np.clip(x,0.,1.)
    return x*x*(3.-2.*x)


def field(points, anchors, motion, width):
    # Bound peak memory when many vertices share the same neighbourhood.
    tree = cKDTree(anchors)
    result = np.zeros_like(points, dtype=float)
    for start in range(0, len(points), 256):
        block = points[start:start+256]
        mat = cKDTree(block).sparse_distance_matrix(tree, 3*width, output_type='coo_matrix')
        mat.data = np.exp(-.5*(mat.data/width)**2)*smooth(3.-mat.data/width)
        mat = mat.tocsr()
        result[start:start+len(block)] = (mat @ motion)/np.maximum(mat.sum(1).A,1.e-10)
    return result


def detect(mesh, zones):
    """Use a shared neutral guide only where native pairing is incomplete."""
    groups = find_pairs(mesh['sourcePosition'], zones)
    from native_panels import eligible
    if eligible(mesh, zones, groups)[0]:
        return Stack(mesh, zones, groups[0])
    return None


def review(mesh, position, shells=()):
    """Check against native geometry even when the neutral already contains a fold."""
    tri = mesh['triangles']
    raw = mesh['sourceBarycentric'] @ mesh['sourcePosition'][mesh['sourceFace']]
    def normals(faces):
        a, b, c = faces.transpose(1, 0, 2)
        return np.cross(b-a, c-a)
    source = normals(raw)
    dot = np.sum(source * normals(position[tri]), axis=1)
    bad = np.flatnonzero((dot <= 0) & np.any(source != 0, axis=1))
    issues = {}
    if len(bad):
        issues['sourceOrientation'] = bad.tolist()
    skipped = [s['members'] for s in shells if 'skipped' in s]
    if skipped:
        issues['skippedRigid'] = skipped
    return issues


def prepare(mesh, zones, guide, fixed_vertices):
    """Run after spacing projection, before height integration.

    Use the returned guide and fixed vertices with the original boundary
    spacing and clearance constraints. Restore the shared area after the
    coupled solve and before assembly clearance. Keep the driver per fit.
    """
    stack = detect(mesh, zones)
    if stack is None:
        return guide, fixed_vertices, None
    base = stack.scaffold(guide)
    if review(mesh, base):
        return guide, fixed_vertices, None
    stack.base = base.copy()
    stack.free = np.setdiff1d(stack.ids, stack.sewn)
    fixed = np.empty(0, int) if fixed_vertices is None else fixed_vertices
    return base, np.union1d(fixed, stack.free), stack


class Stack:
    def __init__(self, mesh, zones, group):
        source_labels = np.full(len(mesh['sourcePosition']), -1)
        for zone in zones['zones']:
            source_labels[zone['sourceFaces']] = zone['id']
        labels = source_labels[mesh['sourceFace']]
        panels=set(group['host_zones']+group['follower_zones'])
        src=mesh['sourcePosition'][mesh['sourceFace']]
        tri=mesh['triangles']
        flat=np.zeros((tri.max()+1,3))
        flat[tri]=mesh['sourceBarycentric']@src
        self.flat=flat
        self.mesh=mesh
        self.t=tri
        self.panel=np.isin(labels,sorted(panels))
        self.outer=np.isin(labels,group['follower_zones'])
        self.all=panels.copy()
        while True:
            children={q['id'] for q in zones['zones'] if q.get('carrier',{}).get('zone') in self.all}
            if children<=self.all:break
            self.all |= children
        self.assembly=np.isin(labels,sorted(self.all))
        self.ids=np.unique(tri[self.assembly])
        self.sewn=np.unique(tri[~self.assembly])
        self.anchordist=cKDTree(flat[self.sewn]).query(flat[self.ids])[0]
        self.driver=np.unique(tri[self.outer])
        self.core=np.unique(tri[self.panel])

    def restore(self, mesh):
        """Preserve support positions and decline a fold at the join."""
        neutral = mesh['position'].copy()
        neutral[self.free] = self.base[self.free]
        issues = review(mesh, neutral)
        if issues:
            return mesh['position'], issues
        return neutral, {}

    def neutral(self,x,strength=1.,width=18.):
        # Transfer one reconstructed displacement to all layers in common space.
        p=self.flat
        ids=self.ids
        d=self.driver
        delta=field(p[ids],p[d],x[d]-p[d],width)
        blend=strength*smooth((self.anchordist-.1)/12.)
        y=x.copy()
        y[ids]+=blend[:,None]*(p[ids]+delta-x[ids])
        return y

    def drape(self,n,x,top,bottom,width=36.,strength=1.):
        p=self.flat
        ids=self.ids
        d=self.core
        # Estimate motion from supported and freely hanging material only.
        free=p[d,1]<bottom
        fixed=p[d,1]>top
        active=d[free|fixed]
        if not free.any() or not fixed.any():
            return x
        delta=field(p[ids],p[active],x[active]-n[active],width)
        blend=strength*smooth((self.anchordist-.1)/18.)
        y=x.copy()
        y[ids]+=blend[:,None]*(n[ids]+delta-x[ids])
        return y

    def piecewise(self,x):
        # Re-evaluate driver motion on original faces to avoid bending one
        # high-resolution tessellation differently from an opposing one.
        p=self.flat
        ids=self.ids
        raw_faces=self.t[self.assembly]
        source=self.mesh['sourceFace'][self.assembly]
        faces=self.mesh['sourcePosition'][source]
        _,ind=cKDTree(p[ids]).query(faces.reshape(-1,3))
        displacement=(x-p)[ids[ind]].reshape(-1,3,3)
        y=x.copy()
        y[raw_faces]=p[raw_faces]+self.mesh['sourceBarycentric'][self.assembly]@displacement
        y[self.sewn]=x[self.sewn]
        return y

    def split(self,x,eps):
        # Numerical separation of two-sided coincident corners.
        p=self.flat
        t=self.t
        n=np.zeros_like(p)
        f=t[self.panel]
        a,b,c=p[f].transpose(1,0,2)
        for i in range(3):
            np.add.at(n,f[:,i],np.cross(b-a,c-a))
        n/=np.maximum(1.e-9,np.linalg.norm(n,axis=1)[:,None])
        y=x.copy()
        ids=self.ids
        y[ids]+=eps*n[ids]*smooth(self.anchordist/3.)[:,None]
        return y

    def scaffold(self, guide):
        proposed=self.neutral(guide)
        # Preserve unsplit supports and all native offsets. Move in native
        # triangles without choosing independent curvatures for the lining.
        return self.split(self.piecewise(proposed),.006)

    def handoff(self,n,x,top,bottom):
        if top <= bottom or not np.any(self.flat[self.core,1]<bottom) or not np.any(self.flat[self.core,1]>top):
            return x
        width=np.clip((top-bottom)*2./3.,18.,60.)
        smooth_pose=self.drape(n,x,top,bottom,width)
        return n + self.piecewise(self.flat+(smooth_pose-n))-self.flat
