"""Experimental UV clipping of a fitting mesh. Requires Shapely 2.1 or later."""
import numpy as np
import shapely as sh
from compare_af_bases import closest_surface

def make_mask(uv):
    polys=sh.polygons(uv)
    return sh.union_all(polys[sh.area(polys)>1.e-14])

def polygons(g):
    if g.geom_type=='Polygon':
        if not g.is_empty and g.area>1e-15: yield g
    elif hasattr(g,'geoms'):
        for part in g.geoms: yield from polygons(part)

def clip_mask(chart,mask):
    # Return parent AF faces and corner barycentrics. AF chart and render
    # coordinates need not be identical. Keep intact cells untouched.
    af=sh.polygons(chart)
    sh.prepare(mask)
    inside=sh.covers(mask,af)
    partial=np.flatnonzero(~inside & sh.intersects(mask,af))
    out=[];parents=[];children=set()
    for i,g in zip(partial,sh.intersection(af[partial],mask)):
        for poly in polygons(g):
            for cell in sh.constrained_delaunay_triangles(poly).geoms:
                if cell.area<=1e-15:continue
                parents.append(i);children.add(i)
                out.append(np.asarray(cell.exterior.coords)[:3])
    idx=np.array(parents,int)
    bc=np.empty((0,3,3))
    if len(idx):
        q=chart[idx]
        basis=q[:,1:]-q[:,:1]
        v=(np.array(out)-q[:,:1])@np.linalg.inv(basis)
        bc=np.concatenate([1-v.sum(axis=2,keepdims=True),v],axis=2)
        reverse=np.linalg.det(bc)<0
        bc[reverse]=bc[reverse,::-1]
        if bc.min() < -1.e-6:raise ValueError('Outside parent')
    par=np.r_[np.flatnonzero(inside),idx]
    bary=np.concatenate([np.broadcast_to(np.eye(3),(inside.sum(),3,3)),bc])
    predicted=np.sum(sh.area(af[par])*np.linalg.det(bary))
    ref=np.sum(sh.area(af[inside]))+np.sum(sh.area(sh.intersection(af[partial],mask)))
    assert abs(predicted-ref)<1.e-9
    return par,bary,len(children)


def cut_fitting_skin(source_uv, chart, positions, normals, render_uv, cloth,
                     *, margin=.0015, loose_margin=.014, edge_margin=.001, clearance_mm=2.):
    """Inputs are per-corner arrays. Source UV and chart must be registered
    in the same unfolded skin space. Keep the render UV independent.
    Parent face and barycentric coordinates preserve attribute lineage.
    """
    if not len(source_uv) or not len(cloth):
        raise ValueError("Expected registered skin and fitted cloth")
    mask = make_mask(source_uv)
    faces = sh.polygons(chart)
    collar = mask.buffer(loose_margin, quad_segs=3)
    near = sh.intersects(faces, collar) & ~sh.covered_by(faces, mask)
    ids = np.flatnonzero(near)
    safe = mask.buffer(margin, quad_segs=3)
    if len(ids):
        probes = np.concatenate([positions[ids], positions[ids].mean(1)[:,None]], axis=1)
        points, inv = np.unique(probes.reshape(-1,3), axis=0, return_inverse=True)
        dist = closest_surface(points, cloth)[0][inv].reshape(-1,4)
        extend = sh.union_all(faces[ids[dist.max(1)>clearance_mm]])
        safe = safe.union(collar.intersection(extend.buffer(edge_margin, quad_segs=2)))
        # Retain extra skin under loose edges only where the fitting
        # surface does not cross the garment. Keep the smaller margin at contacts.
        from mesh_crossings import crossing_pairs
        from v4_ring_contact import strict_crossing
        pairs = crossing_pairs(positions, cloth)
        if len(pairs):
            pairs = pairs[strict_crossing(positions[pairs[:,0]], cloth[pairs[:,1]])]
        extra = collar.intersection(extend.buffer(.005, quad_segs=2))
        if len(pairs):
            avoid = make_mask(chart[np.unique(pairs[:,0])]).buffer(.0006, quad_segs=2)
            extra = extra.difference(avoid)
        safe = safe.union(extra)
    parent, bc, _ = clip_mask(chart, safe)
    if not len(parent) or not np.all(np.linalg.det(bc)>0):
        raise ValueError("Missing or reversed skin")
    return dict(parent=parent, bary=bc, position=bc@positions[parent],
                normal=bc@normals[parent], uv=bc@render_uv[parent])


