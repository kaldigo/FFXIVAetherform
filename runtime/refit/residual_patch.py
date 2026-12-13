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
        ids = ids[distance[owner[ids]] < 40.]
        if not sign or np.any(side[ids] == -sign):
            return final
        side[ids] = sign
    moving = np.flatnonzero(side)
    if not len(moving) or np.intersect1d(moving, locked).size:
        return final
    overlap = -np.min(side[moving] * final[owner[moving], 0])
    shift = np.ceil((overlap + .01) * 10.) / 10.
    if not 0. < shift <= 5.:
        return final
    offset = side * shift * np.clip((40. - distance[owner]) / 20., 0., 1.)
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


def propose(m,z,features,final,addresses,rigid,atlas=None):
    t=m['triangles']
    neutral=m['position']
    fz=face_zones(m,z)
    ext=addresses['crossings'][addresses['exterior']]
    flags=np.flatnonzero(addresses['orientation'])
    if not len(ext)+len(flags):
        return final
    def flags_for(x):
        return (face_cross(neutral,t)*face_cross(x,t)).sum(1)<=0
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
    if atlas and 'waist' in atlas:
        locked=np.union1d(locked,alias[atlas['waist'].ids])
    ref=normal(neutral[t])
    q=alias[t]
    def pairs_changed(y):
        changed=np.flatnonzero((y[t]!=final[t]).any((1,2)))
        hits=new_layer_pairs(y,t,weld,neutral,neutral,changed)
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
            rows=[];cols=[];vals=[];bounds=[]
            def add(I,G,B):
                n=len(I)
                v=local[I]
                sel=v>=0
                R=np.broadcast_to(np.arange(len(bounds),len(bounds)+n)[:,None],v.shape)
                rows.extend(np.repeat(R[sel],3))
                cols.extend((3*v[sel,None]+np.arange(3)).ravel())
                vals.extend(G[sel].ravel())
                bounds.extend(B)
            if len(targets):
                a,b=y[t[targets]].transpose(1,0,2,3)
                axis=axes(a,b)
                gap=gaps(a,b,axis)
                gap[np.linalg.norm(axis,axis=2)<.98]=-np.inf
                ia,ib=targets.T
                if mode==0:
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
            C=coo_matrix((vals,(rows,cols)),shape=(len(bounds),len(free)*3)).tocsr()
            def objective(u):
                short=np.minimum(C@u-bounds,0.)
                return .5*(u@u+1.e4*(short@short)),u+1.e4*(C.T@short)
            opt=minimize(objective,(y[owner[free]]-x[owner[free]]).ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=200,ftol=1e-12))
            step=np.zeros_like(x[owner]);step[free]=opt.x.reshape(-1,3)
            y=x+step[alias]
            if k>=2 and not ((face_cross(y,t[ff])*ref[ff]).sum(1)<=0).any() and not strict_crossing(y[t[targets[:,0]]],y[t[targets[:,1]]]).any():break

        return y

    # Keep the existing complete solve as the first choice.
    targets,ff=ext,flags
    for k in range(8):
        y=packed(solve(final,targets,ff))
        extra=pairs_changed(y)
        bad=np.setdiff1d(np.flatnonzero(flags_for(y)),flags)
        delta=np.linalg.norm(y-final,axis=1)
        print('Local solve',k,'remaining',cross(y).sum(),flags_for(y).sum(),'new',len(extra),'step',delta.max(),flush=True)
        if not len(extra) and not len(bad):
            if delta.max()<=2. and not flags_for(y).any() and not cross(y).any():
                return y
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
        if len(fresh):
            dest=tree.query_ball_point(mid[fresh],radius[fresh]+radius.max()+2*cap)
            for i,j in zip(fresh,dest):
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
                hit=hit[~strict_crossing(a,b)]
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
    best=final
    targets,ff=ext,flags
    def accept(p):
        nonlocal best,targets,ff
        rem,bad=unresolved(p)
        if len(rem)>len(targets) or len(bad)>len(ff):return False
        if len(rem)==len(targets) and len(bad)==len(ff):return False
        best,targets,ff=p,rem,bad
        return True

    if len(ext):
        y = split_opposed_panels(final, neutral, t, fz, ext, owner, alias, locked)
        if y is not final:
            cap = 5.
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
