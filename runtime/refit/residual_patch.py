"""Repair residual crossings and reversed triangles at export precision."""
import numpy as np
from v4_deformation import contact_surface
from v4_deformation import face_cross
from v4_ring_contact import strict_crossing
from v4_overlap import face_zones


def split_opposed_panels(final, neutral, t, fz, ext, owner, alias, locked):
    """Move a mirrored overlap as two assemblies, or leave the fit alone."""
    from scipy.spatial import cKDTree
    q = alias[t]
    # Two independently modelled, mirrored panels may already interpenetrate
    # in the reference. Recover the centre plane across all nearby layers.
    zones = np.unique(fz[ext])
    if len(zones) != 2 or (fz[ext[:, 0]] == fz[ext[:, 1]]).any():
        return final
    sides = [np.unique(q[fz == zone]) for zone in zones]
    if len(sides[0]) != len(sides[1]):
        return final
    medians = [np.median(neutral[owner[i], 0]) for i in sides]
    if medians[0] * medians[1] >= 0 or abs(sum(medians)) > .1:
        return final
    reference = neutral[t[ext]]
    if not strict_crossing(reference[:, 0], reference[:, 1], tol=1.e-10).all():
        return final
    # X is the transverse axis of the body atlas. Do not separate a
    # centre seam, a rigid detail or a continuous panel across the midline.
    distance = cKDTree(final[t[ext]].reshape(-1, 3)).query(final)[0]
    nearby = np.unique(fz[(distance[t] < 8.).any(1)])
    side = np.zeros(len(owner))
    for zone in nearby:
        ids = np.unique(q[fz == zone])
        sign = np.sign(np.median(neutral[owner[ids], 0]))
        ids = ids[distance[owner[ids]] < 80.]
        if not sign or np.any(side[ids] == -sign):
            return final
        side[ids] = sign
    moving = np.flatnonzero(side)
    if not len(moving) or np.intersect1d(moving, locked).size:
        return final
    # Minimum shared displacement with a bounded slope. A uniform shift
    # through the entire overlap also moves well-separated cloth into skin.
    from scipy.spatial.distance import cdist
    knots = owner[moving]
    need = .025 - side[moving] * final[knots, 0]
    seeds = np.flatnonzero(need > 0.)
    if not len(seeds) or need.max() > 8.:
        return final
    offset = np.zeros(len(owner))
    for start in range(0, len(seeds), 128):
        ids = seeds[start:start+128]
        dist = cdist(final[knots], final[knots[ids]])
        offset[moving] = np.maximum(offset[moving], (need[ids] - .145*dist).max(1))
    # If the whole assembly is inside the displacement field it can
    # translate rigidly without distorting any of its triangles.
    if (offset[moving] > 0.).all() and all(np.all(side[ids]) for ids in sides):
        offset[moving] = need.max()
    offset *= side
    y = final.copy()
    y[:, 0] += offset[alias]
    return y

def panel_shape_safe(start, trial, triangles, atlas):
    """Require positive skin clearance and limited strain for the wider move."""
    from v4_deformation import signed_samples

    changed = np.any(start != trial, axis=1)
    if not changed.any() or not atlas or 'targetPosition' not in atlas:
        return False
    faces = triangles[changed[triangles].any(1)]

    def lengths(p):
        g = p[faces]
        return np.linalg.norm(g - np.roll(g, 1, axis=1), axis=2)

    initial = lengths(start)
    if (abs(lengths(trial) - initial) > .15 * initial + .0002).any():
        return False
    body = contact_surface(atlas)
    return bool(np.all(signed_samples(trial[changed], body) > 0.))


def recover_fold(m, final, addresses, owner, alias, locked, solve, changed, revealed, flags_for):
    """Try a shared offset for a compact fold, then resolve adjacent contacts."""
    from scipy.spatial import cKDTree
    from v4_local_contact import packed
    from v4_ring_contact import strict_crossing
    t = m['triangles']
    rest = m['position']
    ext = addresses['crossings'][addresses['exterior']]
    flags = np.flatnonzero(addresses['orientation'])
    seed = np.r_[flags, ext.ravel()]
    if not len(flags) or len(seed) > 48:
        return final
    q = alias[t]
    base = np.unique(q[seed])
    reference = rest[owner]
    if np.ptp(reference[base], axis=0).max() > 60.:
        return final
    offsets = final[owner]-reference
    reflect = np.array([-1., 1., 1.])
    d, j = cKDTree(reference).query(reference*reflect)
    step = np.zeros_like(offsets)
    if d[base].max() <= .05:
        # Mirror displacement only when the opposite patch is sound.
        ids = np.unique(q[np.isin(q, base).any(1)])
        ids = np.setdiff1d(ids[d[ids] < .08], locked)
        if np.intersect1d(j[ids], base).size:
            return final
        step[ids] = offsets[j[ids]]*reflect-offsets[ids]
    else:
        distance = cKDTree(rest[t[seed].ravel()]).query(reference)[0]
        ids = np.setdiff1d(np.flatnonzero(distance < 40.), locked)
        if not len(ids):
            return final
        w = 1.-distance[ids]/40.
        step[ids] = (np.median(offsets[ids],axis=0)-offsets[ids])*(w*w*(3.-2.*w))[:,None]
    if np.linalg.norm(step[ids],axis=1).max(initial=0.) > 20.:
        return final
    initial = trial = packed(final+step[alias])
    guards = np.empty((0,2),int)
    folds = np.empty(0,int)
    for _ in range(8):
        remaining = ext
        if len(ext):
            remaining = ext[strict_crossing(*trial[t[ext]].transpose(1,0,2,3))]
        hit = np.unique(np.vstack((changed(trial), revealed(trial), remaining)),axis=0)
        bad = np.flatnonzero(flags_for(trial))
        if not len(bad)+len(hit):
            return trial
        guards = np.unique(np.vstack((guards,hit)),axis=0)
        folds = np.union1d(folds,bad)
        if len(guards)+len(folds) > 64:
            break
        updated = packed(solve(initial,guards,folds,margin=.002,mode=2,gap_mm=.00025))
        if np.array_equal(updated,trial):
            break
        trial = updated
    return final


def restore_slivers(source, current, flags, locked):
    """Separate extremely thin authored corners before export rounding."""
    from scipy.spatial import cKDTree
    from v4_local_contact import packed
    rest, t = source['position'], source['triangles'][flags]
    edges = np.linalg.norm(rest[t]-np.roll(rest[t],1,axis=1),axis=2)
    ids = np.unique(t[edges.min(1)<.00005])
    if not len(ids):
        return current
    result = current.copy()
    touched = np.zeros(len(current),bool)
    for group in cKDTree(rest).query_ball_point(rest[ids],.001):
        if len(group)<2 or locked[group].any():
            continue
        # Expand only the sub-micron offsets, preserving the fitted centre.
        touched[group] = True
        result[group] = current[group].mean(0)+24.*(rest[group]-rest[group].mean(0))
    if np.linalg.norm(result-current,axis=1).max() > 1.:
        return current
    # A thin edge can straddle a rounding boundary. Shift the affected
    # cluster together by fractions of one float32 step before packing.
    if not touched.any():
        return current
    cells = source['triangles'][touched[source['triangles']].any(1)]
    normal = face_cross(rest,cells)
    axis = int(np.argmax(np.abs(result[touched]).max(0)))
    ulp = np.spacing(np.float32(np.abs(result[touched,axis]).max()))
    for fraction in (0., .25, -.25, .5, -.5):
        trial = result.copy()
        trial[touched,axis] += fraction*ulp
        trial = packed(trial)
        if ((normal*face_cross(trial,cells)).sum(1)>0.).all():
            return trial
    return current


def propose(m,z,features,final,addresses,rigid,atlas=None,*,recovery=False):
    t=m['triangles']
    neutral=m['position']
    ext=addresses['crossings'][addresses['exterior']]
    flags=np.flatnonzero(addresses['orientation'])
    if not len(ext)+len(flags):
        return final
    fz=face_zones(m,z)
    reference_cross=face_cross(neutral,t)
    initial_flags=(reference_cross*face_cross(final,t)).sum(1)<=0
    def flags_for(x):
        changed=np.any(x!=final,axis=1)[t].any(1)
        result=initial_flags.copy()
        result[changed]=(reference_cross[changed]*face_cross(x,t[changed])).sum(1)<=0
        return result
    def cross(x):
        return strict_crossing(x[t[ext[:,0]]],x[t[ext[:,1]]])

    from v4_layer_barrier import axes,gaps
    from v4_local_contact import normal
    from v4_quality import compute_seams, segments
    _,(owner,alias,seam)=compute_seams(m,dict(position=final,triangles=t))

    from v4_ring_contact import new_layer_pairs
    from v4_local_contact import packed
    from scipy.optimize import minimize
    from scipy.sparse import coo_matrix
    weld = addresses['weld']
    before=set(map(tuple,addresses['crossings']))
    skin=np.array([features['materialRoles'][str(int(k))]['role']=='skin' for k in m['sourceMaterial']])[m['sourceFace']]
    locked=np.unique(alias[t[skin|np.isin(fz,rigid)]])
    if len(flags) and not len(ext) and skin[flags].all():
        # An interior skin triangle can turn over before native staging.
        # Never unlock its garment join, edge, or a cloth-contact patch.
        st=alias[t[skin]]
        edges=np.sort(np.stack([st,np.roll(st,1,axis=1)],axis=2).reshape(-1,2),axis=1)
        edges,counts=np.unique(edges,axis=0,return_counts=True)
        border=np.unique(np.r_[edges[counts!=2].ravel(),alias[t[~skin]].ravel()])
        free=np.setdiff1d(alias[t[flags]],border)
        locked=np.setdiff1d(locked,free)
    if atlas and 'waist' in atlas:
        locked=np.union1d(locked,alias[atlas['waist'].ids])
    ref=normal(neutral[t])
    q=alias[t]
    # Include the adjacent body samples that the final audit will measure.
    # Only build rows around vertices involved in unresolved contacts.
    body_rows=None
    if atlas and 'targetPosition' in atlas:
        from v4_deformation import surface,normals
        near_ids=np.flatnonzero(np.isin(q,np.unique(q[np.r_[flags,ext.ravel()]])).any(1)&~skin)
        cells=t[near_ids]
        if len(cells):
            body=contact_surface(atlas)
            centres=final[cells].mean(1)
            _,_,_,_,n,d=surface(centres,body,normals(body))
            near=(d>=-.1)&(d<2.)
            if near.any():
                body_rows=(alias[cells[near]],np.repeat(n[near,None,:]/3,3,axis=1),
                           np.minimum(0.,-.095-d[near]))

            # Constrain the actual vertex and interior probes used by the audit.
            # A triangle centre alone can miss a deep toe or rolled edge.
            from v4_ring_contact import samples_for
            if 'vanilla' in atlas:
                stock=atlas['vanilla']
                flat=m['flatPosition']
                near_ids=near_ids[stock.gap(flat[t[near_ids]].mean(1))>=-.75]
                probe=samples_for(near_ids,flat,t,stock)
                if probe.shape[0]:
                    _,_,_,_,direction,depth=surface(probe@final,body,normals(body))
                    deep=depth<-.1
                    if deep.any():
                        active=probe[deep]
                        rows=active.tocoo()
                        indices=np.zeros((deep.sum(),3),dtype=int)
                        weights=np.zeros_like(indices,dtype=float)
                        slot=np.arange(len(rows.row))-np.repeat(active.indptr[:-1],np.diff(active.indptr))
                        indices[rows.row,slot]=alias[rows.col]
                        weights[rows.row,slot]=rows.data
                        deep_rows=(indices,weights[:,:,None]*direction[deep,None,:],np.full(deep.sum(),.001))
                        body_rows=deep_rows if body_rows is None else tuple(np.concatenate(x) for x in zip(body_rows,deep_rows))

    # Reuse a conservative broad phase for successive candidates.
    # Each moving corner is within two mm of final. Inflation in every
    # direction therefore covers both sides, including moving vs moving.
    from scipy.spatial import cKDTree
    base_tri=final[t]
    lo0,hi0=base_tri.min(1),base_tri.max(1)
    mid0=(lo0+hi0)*.5
    radius0=np.linalg.norm((hi0-lo0)*.5,axis=1)
    tree0=cKDTree(mid0)
    reach=radius0.max()+4*np.sqrt(3.)+1.e-6
    neighborhood={}
    def pairs_changed(y):
        displacement=np.linalg.norm(y-final,axis=1)
        changed=np.flatnonzero((displacement>0)[t].any(1))
        if not len(changed):return np.empty((0,2),int)
        if displacement.max()>2. or len(changed)>4096 or len(neighborhood)>8192:
            hits=new_layer_pairs(y,t,weld,neutral,neutral,changed)
        else:
            fresh=np.array([i for i in changed if i not in neighborhood],int)
            for start in range(0,len(fresh),64):
                ids=fresh[start:start+64]
                for i,j in zip(ids,tree0.query_ball_point(mid0[ids],radius0[ids]+reach)):
                    j=np.asarray(j,int)
                    j=j[((lo0[j]<=hi0[i]+4.000001)&(hi0[j]>=lo0[i]-4.000001)).all(1)]
                    neighborhood[i]=j[~(weld[j,:,None]==weld[i,None,:]).any((1,2))]
            src=np.repeat(changed,[len(neighborhood[i]) for i in changed])
            dst=np.concatenate([neighborhood[i] for i in changed])
            codes=np.unique(np.minimum(src,dst)*np.int64(len(t))+np.maximum(src,dst))
            i,j=np.divmod(codes,len(t))
            a,b=y[t[i]],y[t[j]]
            box=((a.max(1)+1e-8>=b.min(1))&(b.max(1)+1e-8>=a.min(1))).all(1)
            pairs=np.column_stack((i[box],j[box]))
            hits=pairs[strict_crossing(a[box],b[box])]
            from gap_trial import exempt
            inherited=strict_crossing(neutral[t[hits[:,0]]],neutral[t[hits[:,1]]])
            hits=hits[~exempt(t,hits,inherited)]
        return np.asarray([p for p in hits if tuple(p) not in before],int).reshape(-1,2)

    def solve(x,targets,ff,margin=.15,mode=0,hold=None,gap_mm=.003,guard=False):
        seeds=np.unique(q[np.r_[targets.ravel(),ff]])
        free=np.setdiff1d(seeds,locked)
        if hold is not None:
            free=np.setdiff1d(free,np.unique(q[targets[:,hold]]))
        if not len(free):return x
        local=np.full(len(owner),-1)
        local[free]=np.arange(len(free))
        y=x.copy()
        for k in range(7):
            # Keep whole numeric blocks. Boxing every coordinate in a
            # Python list dominates memory on dense contact patches.
            matrices = []
            limits = []
            def add(I, G, B):
                v = local[I]
                sel = v >= 0
                row = np.repeat(np.nonzero(sel)[0], 3)
                col = (3*v[sel, None] + np.arange(3)).ravel()
                matrices.append(coo_matrix((G[sel].ravel(), (row, col)),
                                           shape=(len(I), len(free)*3)).tocsr())
                limits.append(B)
            if body_rows is not None and x is final:
                add(*body_rows)
            if len(targets):
                a,b=y[t[targets]].transpose(1,0,2,3)
                axis=axes(a,b)
                gap=gaps(a,b,axis)
                gap[np.linalg.norm(axis,axis=2)<.98]=-np.inf
                ia,ib=targets.T
                if mode in (0,3):
                    prior=neutral[t[targets]].transpose(1,0,2,3)
                    ax=axes(*prior);g=gaps(*prior,ax)
                    vec=ax[np.arange(len(ia)),g.argmax(1)]
                    gap[(axis@vec[:,:,None]).squeeze(2)<0]=-np.inf
                n=axis[np.arange(len(ia)),gap.argmax(1)]
                # For bystanders use the unmodified fit, not the neutral drape.
                keep=np.asarray([tuple(p) not in before for p in targets])
                margin_mm=np.full(len(ia),gap_mm)
                if guard and keep.any():
                    fa,fb=x[t[targets[keep]]].transpose(1,0,2,3)
                    origins=axes(fa,fb)
                    sep=gaps(fa,fb,origins)
                    sep[np.linalg.norm(origins,axis=2)<.98]=-np.inf
                    best=sep.argmax(1)
                    n[keep]=origins[np.arange(len(best)),best]
                    margin_mm[keep]=np.clip(sep.max(1)*.1,.00012,.00025)
                if mode in (2,3) and not guard:
                    # Linearise the separating axis along with the points.
                    # A face is free to tilt while the vertices on its other side separate.
                    choice=gap.argmax(1)
                    idx=np.arange(len(choice))
                    typ=choice%11
                    idx1=np.where(typ<2,3*typ,(typ-2)//3)
                    idx2=np.where(typ<2,3*typ+1,3+(typ-2)%3)
                    corners=np.concatenate([a,b],1)
                    edges=np.concatenate([np.roll(a,-1,axis=1)-a,np.roll(b,-1,axis=1)-b],1)
                    u,v=edges[idx,idx1],edges[idx,idx2]
                    cross_uv=np.cross(u,v)
                    sign=np.sum(cross_uv*n,1)
                    support=np.concatenate([t[ia],t[ib]],1)
                    left=np.argmin((a*n[:,None]).sum(2),axis=1)
                    right=3+np.argmax((b*n[:,None]).sum(2),axis=1)
                    vec=corners[idx,left]-corners[idx,right]
                    h=(vec*n).sum(1)
                    tangent=(vec-h[:,None]*n)/np.where(abs(sign)>1.e-8,sign,1.)[:,None]
                    tangent[abs(sign)<1.e-8]=0
                    du,dv=np.cross(v,tangent),np.cross(tangent,u)
                    grad=np.zeros_like(corners)
                    for k0,val in [(left,n),(right,-n),(idx1,-du),(idx1//3*3+(idx1+1)%3,du),(idx2,-dv),(idx2//3*3+(idx2+1)%3,dv)]:
                        grad[idx,k0]+=val
                    offset=(grad*(corners-x[support])).sum((1,2))
                    add(alias[support],grad,margin_mm-h+offset)

                else:
                    I=np.stack([np.repeat(t[ia],3,axis=1),np.tile(t[ib],(1,3))],axis=2).reshape(-1,2)
                    N=np.repeat(n,9,axis=0)
                    B=np.repeat(margin_mm,9)-((x[I[:,0]]-x[I[:,1]])*N).sum(1)
                    add(alias[I],np.stack([N,-N],1),B)
            if len(ff):
                v=y[t[ff]]
                n=ref[ff]
                grad=np.cross(np.roll(v,-1,axis=1)-np.roll(v,1,axis=1),n[:,None,:])
                area=(face_cross(y,t[ff])*n).sum(1)
                goal=margin*np.linalg.norm(face_cross(neutral,t[ff]),axis=1)
                scale=np.maximum(np.linalg.norm(grad,axis=(1,2)),1.e-10)
                B=(goal-area+((v-x[t[ff]])*grad).sum((1,2)))/scale
                add(q[ff],grad/scale[:,None,None],B)
            from scipy.sparse import vstack
            C = matrices[0] if len(matrices) == 1 else vstack(matrices, format="csr")
            bounds = np.concatenate(limits)
            matrices.clear()
            limits.clear()
            transpose = C.T
            def objective(u):
                short=np.minimum(C@u-bounds,0.)
                return .5*(u@u+1.e4*(short@short)),u+1.e4*(transpose@short)
            opt=minimize(objective,(y[owner[free]]-x[owner[free]]).ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=200,ftol=1e-12))
            step=np.zeros_like(x[owner]);step[free]=opt.x.reshape(-1,3)
            y=x+step[alias]
            if k>=2 and not ((face_cross(y,t[ff])*ref[ff]).sum(1)<=0).any() and not strict_crossing(y[t[targets[:,0]]],y[t[targets[:,1]]]).any():break

        return y

    # Include any existing contacts that the proposed repair would expose.
    def revealed(y):
        from v4_quality import sight
        old = addresses['crossings']
        hidden = old[np.setdiff1d(np.arange(len(old)), addresses['exterior'])]
        if not len(hidden):
            return hidden
        a,b = y[t[hidden]].transpose(1,0,2,3)
        lines,length = segments(a,b)
        ids = np.flatnonzero((length>=.5)&strict_crossing(a,b))
        if not len(ids):
            return hidden[:0]
        w=np.array([.15,.5,.85])[None,:,None]
        points=(1-w)*lines[ids,0,None]+w*lines[ids,1,None]
        return hidden[ids[(sight(y[t],points.reshape(-1,3)).reshape(-1,3)>=0).any(1)]]

    def translate_common_face(pairs, base):
        """Keep a face intact if tilting it exposes a neighbouring intersection."""
        common = np.intersect1d(pairs[0], pairs[1])
        common = [face for face in common if np.all((pairs == face).any(1))]
        if not common:
            return None
        # Deterministic equal-area directions. Reject directions in a batch
        # against both contacts before checking the surrounding mesh.
        u = np.arange(128) + .5
        z = 2.*u/len(u) - 1.
        angle = u * (np.pi * (3.-np.sqrt(5.)))
        radius = np.sqrt(1.-z*z)
        sphere = np.column_stack((np.cos(angle)*radius, np.sin(angle)*radius, z))
        for face in common:
            group = q[face]
            if np.intersect1d(group, locked).size:
                continue
            moved = np.isin(alias, group)
            ids = np.flatnonzero(moved)
            neighbours = t[moved[t].any(1)]
            current = base[neighbours]
            sizes = np.linalg.norm(current - np.roll(current, 1, axis=1), axis=2)
            v = t[pairs]
            for scale in (.3, .6, 1., 1.5, 1.95):
                directions = sphere * scale
                points = packed(base[v] + moved[v][...,None]*directions[:,None,None,None,:])
                a, b = points.transpose(2,0,1,3,4).reshape(2,-1,3,3)
                ok = ~strict_crossing(a,b).reshape(len(u),-1).any(1)
                for shift in directions[ok]:
                    patch = packed(current + moved[neighbours][...,None]*shift)
                    lengths = np.linalg.norm(patch - np.roll(patch, 1, axis=1), axis=2)
                    if (abs(lengths-sizes) > .15*sizes + .0002).any():
                        continue
                    y = base.copy()
                    y[ids] = packed(base[ids]+shift)
                    if base is not final and (np.linalg.norm(y[ids]-final[ids],axis=1).max()>cap
                                              or cross(y).any()):
                        continue
                    hit, bad = clip(base, y, 1., False, joining=True)
                    if not len(hit)+len(bad) and not len(pairs_changed(y)) and not len(revealed(y)):
                        return y
        return None

    # For small problems try a rotating separation plane before fixed-axis projection.
    policies=[(0,.15,.003)]
    if len(ext)<=64 and len(flags)<=64:
        policies.insert(0,(2,.035,.0005))
    occluded = None
    for policy,margin,gap_mm in policies:
        targets,ff=ext,flags
        for k in range(12):
            y=packed(solve(final,targets,ff,mode=policy,margin=margin,gap_mm=gap_mm))
            extra=pairs_changed(y)
            bad=np.setdiff1d(np.flatnonzero(flags_for(y)),flags)
            delta=np.linalg.norm(y-final,axis=1)
            if delta.max()>2. or len(targets)>512:
                break
            if not len(extra) and not len(bad):
                if delta.max()<=2. and not flags_for(y).any() and not cross(y).any():
                    extra=revealed(y)
                    if not len(extra):
                        return y
                    if occluded is None:
                        occluded = np.vstack((ext,extra))
                else:
                    break
            nt=np.unique(np.vstack([targets,extra]),axis=0)
            nf=np.union1d(ff,bad)
            if len(nt)==len(targets) and len(nf)==len(ff):
                break
            targets,ff=nt,nf

    # The local broad phase includes both faces' possible motion. The full
    # packed audit still decides whether the selected result is usable.
    # A contact on an unrelated panel must not invalidate a clean repair.
    from scipy.spatial import cKDTree
    P=final[t]
    lo,hi=P.min(1),P.max(1)
    mid=(lo+hi)/2
    radius=np.linalg.norm(hi-lo,axis=1)/2
    tree=cKDTree(mid)
    index=coo_matrix((np.ones(t.size,bool),(q.ravel(),np.repeat(np.arange(len(t)),3))),shape=(len(owner),len(t))).tocsr()
    cache={}
    baseline=addresses['orientation']
    cap=2.
    def blockers(changed):
        fresh=np.array([i for i in changed if i not in cache],int)
        # Consume the broad phase before asking for another batch.
        # One long triangle can otherwise expand every list at once.
        reach = radius.max()
        for start in range(0, len(fresh), 64):
            batch = fresh[start:start+64]
            dest = tree.query_ball_point(mid[batch], radius[batch]+reach+2*cap)
            for i,j in zip(batch,dest):
                j=np.asarray(j,int)
                j=j[((lo[j]<=hi[i]+2*cap)&(hi[j]>=lo[i]-2*cap)).all(1)]
                j=j[~np.any(weld[j,:,None]==weld[i,None,:],axis=(1,2))]
                cache[i]=j
        return np.column_stack((np.repeat(changed,[len(cache[i]) for i in changed]),np.concatenate([cache[i] for i in changed])))
    # Some pre-existing internal contacts can become visible if lengthened.
    # Screen short contacts here. The final audit also checks line of sight.
    hidden = addresses['crossings'][np.setdiff1d(np.arange(len(addresses['crossings'])), addresses['exterior'])]
    def lengths(x, pairs):
        return segments(x[t[pairs[:,0]]], x[t[pairs[:,1]]])[1]
    short = hidden[lengths(final,hidden)<.5]
    def clip(base,y,scale,restore=True,joining=False):
        # Start from the last verified displacement. Roll back only offending aliases.
        moved=np.flatnonzero((base[owner]!=y[owner]).any(1))
        if not len(moved):return base if restore else (np.empty((0,2),int),np.empty(0,int))
        trial=base.copy()
        ids=np.flatnonzero(np.isin(alias,moved))
        trial[ids]=packed(base[ids]+scale*(y[ids]-base[ids]))
        bad=np.linalg.norm(trial[ids]-final[ids],axis=1)>cap
        if bad.any():
            undo=np.isin(alias[ids],alias[ids[bad]])
            trial[ids[undo]]=base[ids[undo]]
        touched=np.unique(index[moved].indices)
        pairs=blockers(touched)
        for k in range(12):
            fold=(face_cross(trial,t[touched])*ref[touched]).sum(1)<=0
            flag=touched[fold&~baseline[touched]]
            a,b=trial[t[pairs]].transpose(1,0,2,3)
            use=((a.max(1)>=b.min(1))&(b.max(1)>=a.min(1))).all(1)
            hit=pairs[use][strict_crossing(a[use],b[use])]
            hit=np.array([p for p in np.sort(hit,axis=1) if tuple(p) not in before],int).reshape(-1,2)
            if len(hit):
                a,b=neutral[t[hit]].transpose(1,0,2,3)
                from gap_trial import exempt
                hit=hit[~exempt(t, hit, strict_crossing(a,b))]
            exposed = short[lengths(trial,short)>=.5]
            if joining and len(exposed):
                exposed = exposed[strict_crossing(trial[t[exposed[:, 0]]], trial[t[exposed[:, 1]]])]
            if len(exposed):
                hit = np.vstack((hit,exposed))
            if not len(flag)+len(hit):
                return trial if restore else (hit,flag)
            if not restore:
                return hit,flag
            bad_alias=q[np.r_[flag,hit.ravel()]].ravel()
            revert=ids[np.isin(alias[ids],bad_alias)]
            if not len(revert) or np.array_equal(trial[revert], base[revert]):break
            trial[revert]=base[revert]
        return base
    def unresolved(y):
        return ext[cross(y)],np.flatnonzero(flags_for(y))
    if recovery:
        return recover_fold(m,final,addresses,owner,alias,locked,solve,pairs_changed,revealed,flags_for)
    best=final
    targets,ff=ext,flags
    def accept(p):
        nonlocal best,targets,ff
        rem,bad=unresolved(p)
        if len(rem)>len(targets) or len(bad)>len(ff):return False
        if len(rem)==len(targets) and len(bad)==len(ff):return False
        best,targets,ff=p,rem,bad
        return True

    if occluded is not None and 2 <= len(occluded) <= 8:
        y = translate_common_face(occluded, final)
        if y is not None:
            return y

    if len(ext):
        y = split_opposed_panels(final, neutral, t, fz, ext, owner, alias, locked)
        if y is not final:
            cap = 8.001
            trial = clip(final, y, 1.)
            if (not cross(trial).any() and not flags_for(trial).any()
                    and panel_shape_safe(final, trial, t, atlas)):
                return trial
            cap = 2.
            cache.clear()

    # Refit against newly contacted triangles with a one-sided guard.
    guards=targets
    extra_flags=ff
    for k in range(4):
        proposal=solve(final,guards,extra_flags,gap_mm=.00025,guard=True)
        if np.linalg.norm(proposal-final,axis=1).max()>cap:break
        if proposal is final:break
        hit,bad=clip(final,proposal,1.,False)
        if not len(hit)+len(bad):
            accept(clip(final,proposal,1.))
            break
        updated=np.unique(np.vstack((guards,hit)),axis=0)
        if len(updated)==len(guards) and not len(bad):break
        guards=updated;extra_flags=np.union1d(extra_flags,bad)
    # Resolve disconnected defects independently, keeping untouched regions frozen.
    # First respect the source axis, then try the closest axis or hold
    # one side fixed. Always restart from the last accepted local result.
    for mode,hold,gap in [(0,None,.00025),(1,None,.00025),(1,0,.0002),(1,1,.0002),(0,0,.001),(0,1,.001),(1,None,.003)]:
        if not len(targets)+len(ff):break
        proposal=solve(best,targets,ff,.07,mode,hold,gap)
        if proposal is best:continue
        for scale in (1.,.5,.15):
            if accept(clip(best,proposal,scale)):break

    # Propagate through contacting neighbours until no further constraints
    # are needed. Freeze the starting pose per round, retaining only complete
    # improvements. Bound both iteration count and constraint growth.
    def propagate(guard, iterations, gap, hold=None):
        if not len(targets):
            return
        guards, folds, base = targets, ff, best
        for _ in range(iterations):
            if len(guards) > 512:
                break
            y = solve(base, guards, folds, .05, 0, hold, gap, guard)
            hit, bad = clip(base, y, 1., False)
            updated = np.unique(np.vstack((guards, hit)), axis=0)
            extra = np.union1d(folds, bad)
            accept(clip(base, y, 1.))
            if not len(targets) or (len(updated) == len(guards) and len(extra) == len(folds)):
                break
            guards, folds = updated, extra

    if len(targets) and len(targets) <= 128:
        baseline = flags_for(best)
        short = hidden[lengths(best, hidden) < .5]
        propagate(True, 6, .00045)
        propagate(False, 8, .00045)

    # Locally restore the source relationship across a thin double layer.
    # Fit a proper rotation or a translation with a compact falloff.
    if 0 < len(targets) <= 12:
        for pair in targets.copy():
            if not strict_crossing(*best[t[pair]][:, None])[0]:
                continue
            seed = np.unique(q[pair])
            distance = cKDTree(neutral[owner[seed]]).query(neutral[owner])[0]
            for reach, rotate in ((0., False), (12., True)):
                mask = np.setdiff1d(np.flatnonzero(distance <= reach), locked)
                if not len(mask):
                    continue
                local = np.flatnonzero(np.isin(alias, mask))
                old, new = neutral[owner[mask]], best[owner[mask]]
                source = old - old.mean(0)
                target = new - new.mean(0)
                if rotate:
                    u, _, v = np.linalg.svd(source.T @ target)
                    if np.linalg.det(u @ v) < 0:
                        u[:, -1] *= -1
                    source = source @ (u @ v)
                w = np.clip(1. - distance[mask, None] / max(reach, .01), 0., 1.)
                shift = (source - target) * w
                y = best.copy()
                y[local] += shift[np.searchsorted(mask, alias[local])]
                if accept(clip(best, y, 1.)):
                    break

    # Rejoin coincident source corners across the complete one-ring contact
    # neighbourhood. Preserve authored splits and all existing seam offsets.
    if 0 < len(targets) <= 12:
        pairs = addresses["crossings"]
        neighbors = pairs[np.isin(q[pairs], q[targets]).any((1, 2))]
        y = best.copy()
        for left, right in neighbors:
            delta = neutral[t[left], None] - neutral[t[right]][None]
            a, b = np.where(np.linalg.norm(delta, axis=2) < .0005)
            for i, j in zip(q[left, a], q[right, b]):
                if i == j or i in locked or j in locked:
                    continue
                shift = (best[owner[j]] - best[owner[i]]) * .5
                y[alias == i] = best[alias == i] + shift
                y[alias == j] = best[alias == j] - shift
        # A shared edge can have a long segment but no transverse intersection.
        # Only test growth of surviving pairs when snapping coincident corners.
        accept(clip(best, y, 1., joining=True))
        propagate(False, 6, .00005)
        propagate(False, 6, .00005, 0)
    # Partial progress can uncover a long contact hidden behind a fold.
    # Include it in the same solve rather than discarding unrelated repairs.
    exposed = revealed(best)
    if len(exposed):
        ext = np.vstack((ext,exposed))
        targets,ff = unresolved(best)
        propagate(False, 8, .00025)
        if len(revealed(best)):
            local = np.unique(q[exposed])
            for _ in range(6):
                y = best.copy()
                revert = np.isin(alias,local)
                y[revert] = final[revert]
                hit,bad=clip(final,y,1.,False)
                affected=np.r_[hit.ravel(),bad,revealed(y).ravel()]
                if not len(affected):
                    best = y
                    break
                local = np.union1d(local,q[affected])

    # Preserve the reference side when refining a distorted fold. Allow
    # rotation of the separating plane as the surface straightens. Only
    # commit a complete solution, including newly exposed neighbours.
    remaining, folds = unresolved(best)
    # Moving just one corner can transfer an intersection to the next
    # triangle of a double-sided panel. Clear the entire contact fan from
    # the accepted fit, preserving unrelated repairs and the shared face.
    if len(remaining) == 1 and not len(folds):
        fan = hidden[np.isin(hidden, remaining).any(1)]
        if len(fan):
            fan = fan[strict_crossing(best[t[fan[:, 0]]], best[t[fan[:, 1]]])]
            if 1 <= len(fan) <= 7:
                y = translate_common_face(np.vstack((remaining, fan)), best)
                if y is not None:
                    return y
    if 0 < len(remaining) + len(folds) <= 32:
        cap = 3.
        cache.clear()
        guards, extra = remaining, folds
        for _ in range(7):
            if len(guards) > 512:
                break
            y = packed(solve(best, guards, extra, margin=.015, mode=3, gap_mm=.00025))
            if np.linalg.norm(y-final, axis=1).max() > cap:
                break
            hit, bad = clip(best, y, 1., False, joining=True)
            if not len(hit) + len(bad):
                hit = np.vstack((pairs_changed(y), revealed(y)))
            if not len(hit) + len(bad) and not cross(y).any() and not flags_for(y).any():
                return y
            updated = np.unique(np.vstack((guards, hit)), axis=0)
            flags_now = np.union1d(extra, bad)
            if len(updated) == len(guards) and len(flags_now) == len(extra):
                break
            guards, extra = updated, flags_now
    return best


def improves(report, before, after, candidate):
    """Partial repairs must remove a defect without exposing a different pair."""
    def pairs(data, visible=False):
        ids = data['crossings']
        return set(map(tuple, ids[data['exterior']] if visible else ids))

    return (
        not after['open_seams']
        and candidate['body_centres'] <= before['body_centres']
        and after['deepest_body_probe_mm'] <= report['deepest_body_probe_mm'] + .001
        and not np.any(candidate['orientation'] & ~before['orientation'])
        and pairs(candidate) <= pairs(before)
        and pairs(candidate, True) <= pairs(before, True)
        and any(after[key] < report[key] for key in
                ('exterior_cloth', 'exterior_skin', 'orientation_flags'))
    )
