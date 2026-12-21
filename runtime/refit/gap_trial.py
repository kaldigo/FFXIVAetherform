import numpy as np
from scipy.spatial import cKDTree
from v4_ring_contact import strict_crossing
from mesh_crossings import crossing_pairs

def detect(A,t=None):
    pairs=crossing_pairs(A,A,self_faces=t)
    i,j=pairs.T
    use=i<j
    i,j=i[use],j[use]
    return np.column_stack((i,j))[strict_crossing(A[i],A[j])]

def preserve(g, flat, skin, sheets, report=None, *, register_result=True, native_recovery=False, draped=False):
    """Try local gap restoration without invalidating the coupled solve."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if register_result:
        registry.clear()
    tri = g['triangles']
    ids = np.flatnonzero(~skin)
    parent = g['sourceFace'][ids]
    source = g['sourcePosition']
    native = np.unique(parent)
    old = set(map(tuple, native[detect(source[native])]))
    unique = np.unique(np.sort(tri[ids], 1), axis=0, return_index=True)[1]
    faces = tri[ids[unique]]
    start = g['position']
    spacing = g['boundarySpacingVertex']
    weights = g['boundarySpacingWeight']
    offsets = g['boundarySpacingOffset']
    sheets_by_face = sheets[g['sourceFace']]
    if report is None:
        report = {}

    def audit(x):
        pairs = unique[detect(x[faces], faces)]
        if old and len(pairs):
            pairs = pairs[[tuple(sorted(p)) not in old for p in parent[pairs]]]
        b = ids[pairs]
        if not len(b) or 'sourceBarycentric' not in g:
            return b
        # A child edge can expose a vanilla intersection missed on coarse faces.
        # Compare both children independently before any shared vertex rounding.
        # Never register this local exception against the entire parent pair.
        exact = g['sourceBarycentric'][b] @ source[g['sourceFace'][b]]
        unchanged = np.abs(x[tri[b]] - exact).max(axis=(1, 2, 3)) <= 1e-9
        if not unchanged.any():
            return b
        inherited = unchanged.copy()
        inherited[unchanged] = strict_crossing(exact[unchanged, 0], exact[unchanged, 1])
        return b[~inherited]

    def residual(x):
        delta = np.einsum('ni,nij->nj', weights, x[spacing]) - offsets
        return float(np.linalg.norm(delta, axis=1).max(initial=0))

    # A locked endpoint fixes the entire contact component. Propagating a
    # minimum blend first and resetting only the skin afterwards breaks joins.
    links = np.stack((np.repeat(spacing[:, 0], spacing.shape[1]-1),
                      spacing[:, 1:].ravel()))
    graph = coo_matrix((np.ones(links.shape[1]), tuple(links)), shape=(len(flat),)*2)
    count, component = connected_components(graph, directed=False)
    locked = np.unique(component[tri[skin]])
    alpha = np.ones(len(flat))
    current = start
    history = []
    def contacts(points):
        cloth_ids = ids[unique]
        skin_ids = np.flatnonzero(skin)
        left, right = crossing_pairs(points[tri[cloth_ids]], points[tri[skin_ids]]).T
        a, b = cloth_ids[left], skin_ids[right]
        hit = strict_crossing(points[tri[a]], points[tri[b]])
        return set(zip(a[hit], b[hit]))

    def protect_skin(result, native_control=False):
        # The cloth-only gap audit can accept a repair which pulled fabric
        # through a curved native skin patch. Compare with the coupled solve.
        if result is start or not skin.any():
            return result
        after = contacts(result)
        if not after:
            return result
        original = contacts(start)
        if native_control:
            # Avoid reintroducing contact on close, non-draped surfaces
            # when the cloth repair already cleared its intersections.
            if not draped and not history[-1] and after - original:
                return start
            pairs = np.asarray(sorted(after), int)
            refs = source[g['sourceFace'][pairs]]
            same = np.abs(result[tri[pairs]] - g['sourceBarycentric'][pairs] @ refs).max(axis=(1,2,3))<=.002
            inherited = same & strict_crossing(refs[:,0],refs[:,1])
            # A control dominated by inherited skin contacts is a poor
            # substitute for this solve. Keep the normal shared retry.
            if inherited.sum() >= len(initial_pairs):
                return start
            original.update(map(tuple, pairs[inherited]))
            report['nativeSkinPairs']=int(inherited.sum())
        created = after - original
        if not created:
            return result
        report['skinConflicts'] = len(created)
        # Keep the successful cloth solution if removing local generated
        # skin curvature suffices. Otherwise blend both sides together.
        conflict = np.asarray(sorted(created), int)
        skin_nodes = np.unique(tri[conflict[:, 1]])
        skin_distance = cKDTree(flat[skin_nodes]).query(flat)[0]
        distance = cKDTree(flat[np.unique(tri[conflict])]).query(flat)[0]
        a,b,c = start[tri].transpose(1,0,2)
        reference = np.cross(b-a, c-a)
        if native_control:
            a,b,c = flat[tri].transpose(1,0,2)
            native_normal = np.cross(b-a,c-a)
            inverted = (native_normal*reference).sum(1) <= 0
            # A correction of a pre-existing inversion is not a new flip.
            reference[inverted] = native_normal[inverted]
        valid = np.linalg.norm(reference, axis=1) > 1.e-10
        remaining = set(map(tuple, audit(result)))
        best = result
        for radius, skin_only in ((4., True), (4., False), (12., False), (18., False)):
            blend = np.clip((skin_distance if skin_only else distance)/radius, 0., 1.)
            fraction = np.ones(count)
            np.minimum.at(fraction, component, blend*blend*(3.-2.*blend))
            if skin_only:
                fraction[np.unique(component[tri[~skin]])] = 1.
            trial = result + (flat-result)*(1.-fraction[component,None])
            if residual(trial) > .002:
                continue
            a,b,c = trial[tri].transpose(1,0,2)
            if np.any(valid & ((reference*np.cross(b-a,c-a)).sum(1) <= 0)):
                continue
            conflicts = contacts(trial) - original
            if len(conflicts) >= len(created) or set(map(tuple, audit(trial))) - remaining:
                continue
            if conflicts:
                best, created = trial, conflicts
                continue
            report.update(skinBlendMm=radius, skinOnly=skin_only)
            return trial

        # Native skin can already be at its target. Roll back only the
        # conflicting part of the cloth correction to the coupled solve.
        # Adjacent spacing constraints must move with the same fraction.
        baseline = set(map(tuple, audit(start)))

        def rollback(candidate, seeds):
            gain = np.ones(count)
            for step in range(12):
                previous = gain.copy()
                dist = cKDTree(flat[seeds]).query(flat)[0]
                t = np.clip(dist / 6., 0., 1.)
                np.minimum.at(gain, component, t*t*(3.-2.*t))
                if np.array_equal(previous, gain):
                    break
                trial = start + (candidate-start)*gain[component, None]
                a,b,c = trial[tri].transpose(1,0,2)
                flipped = np.flatnonzero(valid & ((reference*np.cross(b-a,c-a)).sum(1) <= 0))
                skin_added = contacts(trial) - original
                cloth = set(map(tuple, audit(trial)))
                bad = set(flipped)
                for left, right in skin_added | (cloth - baseline):
                    bad.update((left,right))
                if not bad:
                    if len(cloth) < len(baseline) and residual(trial) <= .002:
                        return trial, step+1, len(cloth)
                    break
                seeds = np.unique(tri[sorted(bad)])
            return start, 0, len(baseline)

        accepted, steps, left = rollback(result, np.unique(tri[conflict[:, 0]]))
        if left and best is not result:
            # A safe portion of the skin blend may let us keep more of
            # the cloth repair. Never trade away a better cloth result.
            seeds = np.unique(tri[np.asarray(sorted(created), int)])
            alternative, n, unresolved = rollback(best, seeds)
            if unresolved < left:
                accepted, steps, left = alternative, n, unresolved
                report['partialSkinBlend'] = True
        if accepted is not start:
            report.update(skinRollbacks=steps, remaining=left)
        return accepted

    def finish(result, reason, *, checked=False):
        if result is not start and not checked:
            result = protect_skin(result)
            if result is start:
                reason = 'skin contact'
                report.pop('assemblySupport', None)
        if report.get('skinRollbacks'):
            reason = 'partial' if report['remaining'] else 'repaired'
        report.update(reason=reason, pairs=history, originalSpacingMm=residual(start),
                      finalSpacingMm=residual(result), changedVertices=int(np.count_nonzero(
                          np.any(result != start, axis=1))))
        print('Source gap result', report, flush=True)
        # Inheritance belongs to vanilla, even when neutral repair fails.
        # Feasibility probes must never overwrite the active mesh's mapping.
        if register_result:
            register(tri, skin, g['sourceFace'], old)
        return result

    def salvage(candidate, reason):
        # A single inverted corner must not discard a whole garment's
        # correction. Restore unsupported neighborhoods on both layers.
        # Recheck actual pairs, not just their counts, after each rollback.
        if len(history) < 2 or history[-1] >= history[0]:
            return finish(start, reason)
        baseline = set(map(tuple, initial_pairs))
        a,b,c = start[tri].transpose(1,0,2)
        reference = np.cross(b-a,c-a)
        valid = np.linalg.norm(reference,axis=1)>1.e-10
        gain = np.ones(count)
        trial = candidate
        for step in range(7):
            a,b,c = trial[tri].transpose(1,0,2)
            flips = np.flatnonzero(valid & ((reference*np.cross(b-a,c-a)).sum(1)<=0))
            bad = set(flips)
            if not bad:
                left = set(map(tuple, audit(trial)))
                for pair in left - baseline:
                    bad.update(pair)
                if not bad:
                    if len(left) >= len(baseline) or residual(trial) > .002:
                        break
                    report.update(localRecovery=reason, remaining=len(left), localRollbacks=step)
                    return finish(trial, 'partial' if left else 'repaired')
            seeds = np.unique(tri[sorted(bad)])
            previous = gain.copy()
            t = np.clip(cKDTree(flat[seeds]).query(flat)[0]/6.,0.,1.)
            np.minimum.at(gain, component, t*t*(3.-2.*t))
            if np.array_equal(gain,previous):
                break
            trial = start + (candidate-start)*gain[component,None]
        # Preserve the original triangulated surface only after local rollback
        # failed. Never replace a feasible curvature solve or a shared trial.
        if (native_recovery and register_result
                and "sourceBarycentric" in g and residual(flat) <= .002
                and not len(audit(flat))):
            previous = report.copy()
            control = protect_skin(flat.copy(), native_control=True)
            if control is not start and not report.get("remaining", 0):
                report.update(nativeRecovery=reason, remaining=0)
                return finish(control, "repaired", checked=True)
            report.clear()
            report.update(previous)
        return finish(start, reason)

    for step in range(9):
        pairs = audit(current)
        if not history:
            initial_pairs = pairs
        history.append(len(pairs))
        # Only retain a near-complete repair if every residual face is
        # already on its native control. Repeating the blend cannot help it.
        partial = (0 < len(pairs) < .01 * history[0] and len(history) > 1
                   and len(pairs) < history[-2] and residual(current) <= .002
                   and np.allclose(current[np.unique(tri[pairs])],
                                   flat[np.unique(tri[pairs])], rtol=0, atol=1.e-10))
        if not len(pairs) or partial:
            if current is start:
                return finish(start, 'clear')
            def area(x):
                a,b,c = x[tri].transpose(1,0,2)
                return np.cross(b-a, c-a)
            before = area(start)
            if np.any((np.linalg.norm(before,axis=1)>1e-10) &
                      (np.sum(before*area(current),axis=1)<=0)):
                return salvage(current, 'orientation')
            return finish(current, 'partial' if partial else 'repaired')
        if step == 8:
            return salvage(current, 'iteration_limit')
        hit = np.unique(pairs)
        for sheet in np.unique(sheets_by_face[hit]):
            seed = np.unique(tri[hit[sheets_by_face[hit]==sheet]])
            region = np.unique(tri[sheets_by_face==sheet])
            d = cKDTree(flat[seed]).query(flat[region])[0]
            blend = np.clip(d/18., 0, 1)
            alpha[region] = np.minimum(alpha[region], blend*blend*(3-2*blend))
        fraction = np.ones(count)
        np.minimum.at(fraction, component, alpha)
        fraction[locked] = 1.
        alpha = fraction[component]
        candidate = start + (flat-start)*(1-alpha[:,None])
        if not np.isfinite(candidate).all():
            raise ValueError('Nonfinite source-gap candidate')
        if np.array_equal(candidate,current):
            # Discard unsafe portions of a stalled repair as coupled neighborhoods.
            if len(history)<2 or history[-1]>=history[0]:return finish(start,'stalled')
            def keys(p):return p[:,0].astype(np.int64)*len(tri)+p[:,1]
            def skin_hits(x):
                if not skin.any():return np.empty((0,2),int)
                h=detect(x[tri],tri)
                h=h[skin[h].sum(1)==1]
                return h
            original_skin=keys(skin_hits(start))
            baseline=keys(initial_pairs)
            def areas(x):
                a,b,c=x[tri].transpose(1,0,2)
                return np.cross(b-a,c-a)
            normals=areas(start)
            valid=np.linalg.norm(normals,axis=1)>1.e-10
            gain=np.ones(count)
            attempt=current
            for i in range(12):
                flipped=np.flatnonzero(valid & ((normals*areas(attempt)).sum(1)<=0))
                created=pairs[~np.isin(keys(pairs),baseline)]
                cross=skin_hits(attempt)
                bad_skin=cross[~np.isin(keys(cross),original_skin)]
                created=np.vstack([created,bad_skin])
                print('local rollback',i,len(pairs),len(created),len(flipped),residual(attempt),flush=True)
                if not len(created) and not len(flipped):
                    if len(pairs)<history[0] and residual(attempt)<=.002:
                        report.update(remaining=len(pairs),rollbacks=i)
                        proposed=assemble(attempt,flat,tri,skin,sheets_by_face,component,locked,pairs,report)
                        # A stalled blend can erase authored relief across entire
                        # panels. Only keep it if the pinned assembly itself
                        # removes residual pairs without introducing new ones.
                        if proposed is not attempt and residual(proposed)<=.002:
                            remaining = audit(proposed)
                            report['assembly_remaining'] = len(remaining)
                            if len(remaining) < len(pairs) and np.isin(keys(remaining), keys(pairs)).all():
                                return finish(proposed, 'partial')
                        report.pop('assemblySupport', None)
                        report['partialRejected'] = 'no safe assembly improvement'
                        return finish(start, 'stalled')
                    break
                seeds=np.unique(tri[np.r_[flipped,created.ravel()]])
                dist=cKDTree(flat[seeds]).query(flat)[0]
                b=np.clip(dist/12.,0,1)
                np.minimum.at(gain,component,b*b*(3-2*b))
                attempt=start+(current-start)*gain[component,None]
                pairs=audit(attempt)
            return finish(start,'stalled')


        if residual(candidate) > .002:
            return finish(start, 'spacing')
        current = candidate

registry={}
def register(tri,skin,parent,old):
    registry.clear()
    registry.update({tuple(row):int(i) for row,i in zip(tri[~skin],parent[~skin])})
    registry[None]=old

def rebind(surface, features):
    """Retain native exemptions when the active drape triangulation changes."""
    if None not in registry:
        return
    native_skin = np.array([features['materialRoles'][str(int(k))]['role'] == 'skin'
                            for k in surface['sourceMaterial']])
    parent = surface['sourceFace']
    register(surface['triangles'], native_skin[parent], parent, registry[None])


def exempt(tri,pairs,inherited):
    if not registry:return inherited
    for k,(a,b) in enumerate(pairs):
        i=registry.get(tuple(tri[a]))
        j=registry.get(tuple(tri[b]))
        if i is not None and j is not None:
            inherited[k]=tuple(sorted((i,j))) in registry[None]
    return inherited

def assemble(x,flat,t,skin,lab,component,locked,pairs,report):
    import numpy as np
    from scipy.spatial import cKDTree
    from scipy.sparse.csgraph import connected_components
    from mesh_crossings import self_crossings
    from v4_ring_contact import strict_crossing
    pairs=pairs[lab[pairs[:,0]]!=lab[pairs[:,1]]]
    if not len(pairs) or not skin.any():return x
    skin_ids=np.unique(t[skin])
    tree=cKDTree(flat[skin_ids])
    centres=flat[t[pairs]].mean((1,2))
    close=tree.query(centres)[0]<10
    centres,pairs=centres[close],pairs[close]
    if not len(pairs):return x
    tr=cKDTree(centres)
    count,groups=connected_components(tr.sparse_distance_matrix(tr,16.,output_type='coo_matrix'),directed=False)
    def normals(y):
        a,b,c=y[t].transpose(1,0,2)
        return np.cross(b-a,c-a)
    stats=report['assemblies']=[]
    used=np.zeros(len(x),bool)
    for k in range(count):
        h=pairs[groups==k]
        if len(h)<3:continue
        core=np.unique(t[h])
        rec=dict(pairs=len(h),core=len(core),locked=int(np.isin(component[core],locked).sum()))
        stats.append(rec)
        v=np.unique(t[np.isin(lab,np.unique(lab[h]))])
        dist=cKDTree(flat[core]).query(flat[v])[0]
        support=v[dist<18]
        fade=np.clip(1-dist/18,0,1)
        influence=np.zeros(component.max()+1)
        np.maximum.at(influence,component[v],fade*fade*(3-2*fade))
        influence[locked]=0
        gain=influence[component]
        mask=(gain[t]>0).any(1)
        if used[gain>0].any():continue
        base=normals(x)

        # Interpolate the anchor motion in rest space, independent of layer IDs.
        fixed=np.flatnonzero(np.isin(component,locked))
        near=cKDTree(flat[core]).query(flat[fixed])[0]<30
        pins=fixed[near]
        drivers=np.flatnonzero(gain>0)
        dist,j=cKDTree(flat[pins]).query(flat[drivers],k=min(12,len(pins)))
        dist,j=dist.reshape(len(drivers),-1),j.reshape(len(drivers),-1)
        w=1./np.maximum(dist,.05)**2
        motion=np.einsum('ij,ijk->ik',w/w.sum(1)[:,None],(x-flat)[pins[j]])
        shift=np.zeros_like(x)
        shift[drivers]=flat[drivers]+motion-x[drivers]
        grouped=np.zeros((len(influence),3))
        np.add.at(grouped,component,shift)
        grouped/=np.bincount(component)[:,None]
        # Reuse conservative swept boxes for the whole line search.
        bounds=np.concatenate([x[t],(x+(grouped*influence[:,None])[component])[t]],axis=1)
        possible=self_crossings(bounds,t,1.e-8,moving=mask,test=lambda a,b:np.ones(len(a),bool))
        def local(y):
            i,j=possible.T
            return set(map(tuple,possible[strict_crossing(y[t[i]],y[t[j]])].tolist()))
        old=local(x)
        best=len(old)
        before=x
        for step in (1.,.5):
            fraction=influence*step
            for it in range(12):
                trial=before+(grouped*fraction[:,None])[component]
                flips=np.flatnonzero((base*normals(trial)).sum(1)<=0)
                hits=local(trial)
                bad=hits-old
                if not bad and not len(flips):
                    if len(hits)<best:
                        best=len(hits)
                        x=trial
                        rec.update(removed=len(old)-best,step=step,iteration=it,moved=int(np.any(x!=before,axis=1).sum()))
                    break
                problem=np.unique(np.r_[flips,np.array(list(bad),int).ravel()])
                change=np.unique(component[t[problem]])
                fraction[change]*=.5 if it<6 else 0.
        if not np.array_equal(x[skin_ids],before[skin_ids]):raise AssertionError('moved skin')
        rec['max_shift_mm']=float(np.linalg.norm(x-before,axis=1).max())
        if best<len(old):
            used[gain>0]=True
            rec['accepted']=True
            report.setdefault('assemblySupport',[]).extend(np.flatnonzero(np.isin(component,component[support])).tolist())
    return x
