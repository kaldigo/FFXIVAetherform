"""Soft source-layer bindings shared by curvature projection and normal integration."""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.spatial import cKDTree
from compare_af_bases import point_triangle
from v4_ring_contact import strict_crossing


def source_links(flat, tri, cloth, sheets, parent, native):
    """Pair overlapping cloth before introducing any reconstructed curvature.

    Sample interiors and edges in both directions. A face can have several
    close neighbours, but each sample follows only its closest valid layer.
    """
    if sheets is None or len(np.unique(sheets[cloth])) < 2:
        return None
    limit = 3.
    faces = tri[cloth]
    labels = sheets[cloth]
    parents = parent[cloth]
    xyz = flat[faces]
    center = xyz.mean(1)
    radius = np.linalg.norm(xyz-center[:,None],axis=2).max(1)
    normal = np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])
    normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1.e-12)
    tree = cKDTree(center)
    # The short list is a proximity heuristic, never a collision exemption.
    blocks = []
    samples = np.vstack((np.full((1,3),1./3.), (1.-np.eye(3))*.5))
    for begin in range(0,len(faces),2048):
        sel = np.arange(begin,min(begin+2048,len(faces)))
        d, other = tree.query(center[sel], k=min(16,len(faces)))
        row, col = np.nonzero((labels[sel,None]!=labels[other]) &
                              (d<=limit+radius[sel,None]+radius[other]))
        a, b = sel[row], other[row,col]
        parallel = np.abs(np.einsum('ij,ij->i',normal[a],normal[b])) >= .8
        a,b = a[parallel],b[parallel]
        if not len(a):
            continue
        near = ~strict_crossing(native[parents[a]], native[parents[b]])
        a,b = a[near],b[near]
        for u in samples:
            q = u @ xyz[a]
            dist, bary = point_triangle(q,xyz[b])
            diff = q - np.einsum('ij,ijk->ik',bary,xyz[b])
            side = np.einsum('ij,ij->i',diff,normal[b])
            valid = (dist<=limit) & (dist**2-side**2<=.05**2)
            i = np.flatnonzero(valid)
            if not len(i):
                continue
            rank = i[np.lexsort((b[i],dist[i],a[i]))]
            pick = rank[np.r_[True,np.diff(a[rank])!=0]]
            vertices = np.column_stack((faces[a[pick]],faces[b[pick]]))
            weights = np.column_stack((np.broadcast_to(u,(len(pick),3)),-bary[pick]))
            blocks.append((vertices,weights,normal[b[pick]],dist[pick]))
    if not blocks:
        return None
    vertices,w,n,d = (np.concatenate(v) for v in zip(*blocks))
    links = coo_matrix((w.ravel(),(np.repeat(np.arange(len(w)),6),vertices.ravel())),
                       shape=(len(w),len(flat))).tocsr()
    # Welded copies already share their coordinates. Do not tether them twice.
    keep = np.asarray(abs(links).sum(1)).ravel()>1.e-8
    if not keep.any():
        return None
    return SharedField(links[keep],n[keep],d[keep],flat)


class SharedField:
    def __init__(self, links, axes, distance, flat):
        self.links = links
        self.offset = links @ flat
        self.axes = axes
        self.strength = (1.-(distance/3.)**2)**2

    def projection(self, position):
        # Solve for one displacement on tight pairs. Relax the vector tie
        # with distance, preserving the authored nonzero offset on both sides.
        lhs = self.links.T @ diags(40.*self.strength**2)
        return lhs @ self.links, lhs @ (self.offset-self.links @ position)

    def height(self, position, direction):
        # Preserve signed normal separation, allowing tangential sliding.
        # Evaluate at both barycentric addresses with each corner's own axis.
        m = self.links.tocoo()
        coeff = np.einsum('ij,ij->i',self.axes[m.row],direction[m.col])
        c = coo_matrix((m.data*coeff,(m.row,m.col)),shape=m.shape).tocsr()
        rhs = np.einsum('ij,ij->i',self.axes,self.offset-self.links @ position)
        lhs = c.T @ diags(24.*self.strength)
        return lhs @ c,lhs @ rhs



def neutral_score(mesh, flat, skin_faces):
    """Measure the actual returned mesh. Failed trials can report zero pairs before rollback."""
    from gap_trial import detect
    tri = mesh['triangles']
    pos = mesh['position']
    def areas(points):
        a, b, c = points[tri].transpose(1, 0, 2)
        return np.cross(b-a, c-a)
    folds = np.count_nonzero((areas(flat)*areas(pos)).sum(1) <= 0.)
    cloth = np.ones(len(tri), bool)
    cloth[np.asarray(skin_faces, int)] = False
    ids = np.flatnonzero(cloth)
    ids = ids[np.unique(np.sort(tri[ids], axis=1), axis=0, return_index=True)[1]]
    hits = ids[detect(pos[tri[ids]], tri[ids])]
    source = mesh['sourcePosition'][mesh['sourceFace'][hits]]
    keep = ~strict_crossing(source[:,0], source[:,1])
    hits, source = hits[keep], source[keep]
    if len(hits):
        exact = mesh['sourceBarycentric'][hits] @ source
        same = np.abs(pos[tri[hits]] - exact).max(axis=(1,2,3)) <= 1.e-9
        hits = hits[~(same & strict_crossing(exact[:,0], exact[:,1]))]
    return dict(crossings=len(hits), folds=int(folds))


def prefer_shared(original, trial):
    if trial['crossings'] >= original['crossings'] or trial['folds'] > original['folds']:
        return False
    # A failed orientation repair is particularly vulnerable to additional
    # stress during contact. Require improvement before repair as well.
    return original['reason'] != 'orientation' or trial['initial'] < original['initial']


def select_reconstruction(output, solve, panel, flat, skin_faces):
    """Only retry an unresolved neutral reconstruction. Keep panel and disk state together."""
    import json
    from copy import deepcopy
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from gap_trial import registry

    folder = output / 'reconstruction'
    def evaluate(path, current, shared):
        mesh = solve(path, current, shared)
        gap = json.loads((path/'source-gap.json').read_bytes())
        stats = dict(reason=gap['reason'], initial=gap['pairs'][0])
        if shared or stats['reason'] in ('stalled', 'orientation', 'iteration_limit'):
            stats.update(neutral_score(mesh, flat, skin_faces))
        return stats

    fresh_panel = deepcopy(panel)
    first = evaluate(folder, panel, False)
    decision = dict(selected='original', original=first)
    if 'crossings' in first and first['crossings']:
        saved = registry.copy()
        with TemporaryDirectory(dir=output, prefix='neutral-') as scratch:
            trial = Path(scratch)/'shared'
            try:
                second = evaluate(trial, fresh_panel, True)
            except (ValueError, np.linalg.LinAlgError) as error:
                decision['rejected'] = str(error)
            else:
                decision['shared'] = second
                if prefer_shared(first, second):
                    folder.rename(Path(scratch)/'original')
                    try:
                        # Windows scanners can temporarily hold the new tree open.
                        import time
                        for delay in (.05, .1, .2, .4, .8, 0):
                            try:
                                trial.rename(folder)
                                break
                            except PermissionError:
                                if not delay:
                                    raise
                                time.sleep(delay)
                    except OSError:
                        (Path(scratch)/'original').rename(folder)
                        raise
                    decision['selected'] = 'shared'
                    panel = fresh_panel
            finally:
                if decision['selected'] == 'original':
                    registry.clear()
                    registry.update(saved)
    record = folder/'source-gap.json'
    gap = json.loads(record.read_bytes())
    gap['selection'] = decision
    record.write_text(json.dumps(gap, indent=2)+'\n')
    return panel
