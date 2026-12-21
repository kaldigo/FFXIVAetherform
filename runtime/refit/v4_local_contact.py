"""Bounded V4 contact repair with local checks and a single final audit."""
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import factorized
from scipy.spatial import cKDTree

from compare_af_bases import closest_surface
from v4_deformation import contact_surface, positional_pairs, signed_samples
from v4_quality import audit, segments
from v4_ring_contact import samples_for, separating_axis, strict_crossing
from v4_shared_drape import fade
from v4_source_contours import project_native_points


max_displacement = .9
# Bound proposal checks, independent of machine speed and scheduling.
# The outer job watchdog handles a timeout as a failed job, never a partial fit.
MAX_CONTACT_CHECKS = 2560
MAX_FOLD_CHECKS = 192


def key(pairs):
    return (pairs[:,0].astype(np.int64)<<32)|pairs[:,1]


def normal(p):
    e=np.cross(p[...,1,:]-p[...,0,:],p[...,2,:]-p[...,0,:])
    return e/np.maximum(np.linalg.norm(e,axis=-1,keepdims=True),1.e-12)


def tri_frame(p):
    t=p[...,1,:]-p[...,0,:]
    t/=np.maximum(np.linalg.norm(t,axis=-1,keepdims=True),1.e-12)
    n=normal(p)
    return np.stack([t,np.cross(n,t),n],axis=-1)


def packed(p):
    """Match AnalyzedWriter's float32 millimetres and subsequent model-unit division."""
    return (p.astype(np.float32) / np.float32(1000.)).astype(np.float64) * 1000.

class Contact:
    def __init__(self, mesh, source, zones, addresses, groups, seam_edges):
        self.p = packed(mesh["position"])
        self.tri = mesh["triangles"]
        self.rest = source["position"]
        self.flat = source["flatPosition"]
        self.reference = self.rest[self.tri]
        self.full_source = self.flat[self.tri]
        self.prev = self.p[self.tri]
        self.skin = addresses["skin_faces"]
        native_zones = np.full(len(source["sourcePosition"]), -1, dtype=int)
        for zone in zones["zones"]:
            native_zones[zone["sourceFaces"]] = zone["id"]
        self.zone = native_zones[mesh["sourceFace"]]
        self.native_zones = native_zones
        self.edges = np.unique(np.sort(self.tri[:, [[0,1],[1,2],[2,0]]].reshape(-1,2), axis=1), axis=0)
        seams = positional_pairs(self.rest, self.flat).indices.reshape(-1,2)
        self.boundary = np.vstack((seams, seam_edges))
        self.weld = addresses["weld"]
        self.normal0 = normal(self.reference)
        self.rot = tri_frame(self.prev) @ tri_frame(self.reference).transpose(0,2,1)
        self.initial_flags = addresses["orientation"]
        self.initial_pairs = addresses["crossings"]
        self.targets = self.initial_pairs[addresses["exterior"]]
        self.near_gap = {}
        for group in groups:
            for outside in group["host_zones"]:
                for inside in group["follower_zones"]:
                    self.near_gap[(outside, inside)] = 1.
                    self.near_gap[(inside, outside)] = -1.

    def axis(self,pair,current,policy):
            a,b=pair
            A,B=current[self.tri[pair]]
            now=np.array([A,B])
            g0,near=separating_axis(now)
            source,src_axis=separating_axis(self.reference[pair])
            if source<-.000001:
                source,src_axis=separating_axis(self.full_source[pair])
            # The source direction rotates with the local fabric.
            source0=self.rot[a]@src_axis; source1=self.rot[b]@src_axis
            source_current=source0+source1
            if np.linalg.norm(source_current)<1.e-7:
                source_current=source0
            source_current/=max(np.linalg.norm(source_current),1.e-12)
            radius=lambda n:float((A@n).min()-(B@n).max())
            order=self.near_gap.get((int(self.zone[a]),int(self.zone[b])),0.)
            if order:
                host=a if order>0 else b
                ordering=order*normal(current[self.tri[host]])
            elif self.skin[a] != self.skin[b]:
                host=a if self.skin[a] else b
                ordering=(-1. if host==a else 1.)*normal(current[self.tri[host]])
            elif source>1.e-5:
                ordering=source_current
            else:
                ordering=None
            if policy=='source':
                directions=[source_current] if source>=-1.e-7 else []
                if ordering is not None:
                    directions.append(ordering)
            else:
                ea=np.roll(A,-1,axis=0)-A;eb=np.roll(B,-1,axis=0)-B
                directions=list(np.vstack((normal(A),normal(B),np.cross(ea[:,None],eb).reshape(-1,3),near,source_current)))
                directions=[d/np.linalg.norm(d) for d in directions if np.linalg.norm(d)>1.e-9]
                directions+=list(-np.asarray(directions))
                if ordering is not None:
                    directions=[d for d in directions if d@ordering>.20]+[ordering]
            if not len(directions):
                directions=[near]
            direction=max(directions,key=radius)
            # Stay on the current material side when an adjacent pair hasn't collided.
            if g0>=0 and radius(direction)<-.04:
                direction=near
            return direction


def contact_binding(stock,fit,zone,decision,links):
    t=fit['triangles']
    fz=zone[fit['sourceFace']]
    flat=stock['flatPosition']
    n=len(flat)
    owner,key,seam_edges=links
    tie=sparse.csr_matrix((np.ones(n),(np.arange(n),key)),shape=(n,len(owner)))
    host=decision['primary_host_zones']
    if not host:
        return tie,owner,key,None,0
    hosts=np.unique(t[np.isin(fz,host)])
    native=np.flatnonzero(np.isin(zone,host))
    peers=decision['primary_follower_zones']+decision['detected_zones']
    chosen=np.setdiff1d(np.unique(t[np.isin(fz,peers)]),hosts)
    if not len(chosen) or not len(native):
        return tie,owner,key,None,0
    d,j,b=closest_surface(flat[chosen],stock['sourcePosition'][native])
    weight=fade((20.-d)/10.)
    own=np.isin(chosen,np.unique(t[np.isin(fz,decision['primary_follower_zones'])]))
    weight[own]=1.
    active=weight>1.e-8
    chosen,j,b,weight,own=[x[active] for x in (chosen,j,b,weight,own)]
    addr,_,_=project_native_points(stock,native[j],b)
    if 'overlayOwner' in stock:
        direct = stock['overlayOwner'][chosen]
        valid = direct >= 0
        addr = sparse.diags((~valid).astype(float)) @ addr + sparse.csr_matrix(
            (np.ones(valid.sum()),(np.flatnonzero(valid),direct[valid])), shape=addr.shape)
    weighted=sparse.csr_matrix((weight,(chosen,np.arange(len(chosen)))),shape=(n,len(chosen)))
    diagonal=np.ones(n);diagonal[chosen]-=weight
    priority=np.zeros(n);priority[chosen]=weight;priority[hosts]=2.
    order=np.lexsort((np.arange(n),-priority,key))
    rep=order[np.r_[True,np.diff(key[order])!=0]]
    operator=((sparse.diags(diagonal)+weighted@addr)[rep]@tie)[key].tocsr()
    operator.eliminate_zeros()
    print('CONTACT BINDING',int((~own).sum()),'overlap vertices',flush=True)
    full=(weight>=1.-1.e-8)&(rep[key[chosen]]==chosen)
    return operator,rep,key,(chosen,addr,full),int((~own).sum())


class LocalChecks:
    def __init__(self,c,atlas):
        self.c=c
        self.t=c.tri
        xyz=c.p[self.t]
        self.low=xyz.min(axis=1)
        self.high=xyz.max(axis=1)
        self.center=(self.low+self.high)*.5
        half=(self.high-self.low)*.5
        radius=np.linalg.norm(half,axis=1)
        self.radius=radius
        self.tree=cKDTree(self.center)
        self.max_radius=radius.max()
        self.neighbors={}
        self.prior_state=None
        self.validated={}
        self.pair_cache={}
        self.cache_size=0
        self.incidence = sparse.csr_matrix((np.ones(self.t.size, bool),
            (self.t.ravel(), np.repeat(np.arange(len(self.t)),3))), shape=(len(c.p),len(self.t)))
        self.before=key(c.initial_pairs)
        self.protected_hidden = np.empty(0, dtype=np.int64)
        self.rest=c.rest[self.t]
        self.audit_checks=0
        self.body_checks=0
        self.broad_pairs=0
        self.near={}
        self.labels=np.asarray(c.skin,dtype=bool)
        self.source_body=atlas["vanilla"]
        self.target_body=contact_surface(atlas)
        self.seam=c.boundary
        self.gap=np.linalg.norm(c.p[self.seam[:,0]]-c.p[self.seam[:,1]],axis=1)

    def candidates(self,moved):
        token=moved.tobytes()
        if token in self.pair_cache:return self.pair_cache[token]
        missing=np.array([i for i in moved if i not in self.neighbors],int)
        pad=2.*max_displacement
        found=self.tree.query_ball_point(self.center[missing],self.radius[missing]+self.max_radius+np.sqrt(3.)*pad)
        for i,ids in zip(missing,found):
            ids=np.asarray(ids,int)
            box=(self.low[ids]<=self.high[i]+pad).all(axis=1)&(self.high[ids]>=self.low[i]-pad).all(axis=1)
            ids=ids[box]
            welded=(self.c.weld[ids,:,None]==self.c.weld[i][None,None,:]).any(axis=(1,2))
            self.neighbors[i]=ids[~welded]
        dst=np.concatenate([self.neighbors[i] for i in moved])
        src=np.repeat(moved,[len(self.neighbors[i]) for i in moved])
        # Deduplicate one scalar per pair instead of sorting structured rows.
        keys=np.unique((np.minimum(src,dst).astype(np.int64)<<32)|np.maximum(src,dst))
        pairs=np.column_stack((keys>>32,keys&0xffffffff))
        if self.cache_size+pairs.nbytes+len(token)<16*1024**2:
            self.pair_cache[token]=pairs
            self.cache_size+=pairs.nbytes+len(token)
        return pairs

    def body_safe(self,p,changed):
        relevant=changed[~self.labels[changed]]
        fresh=np.array([i for i in relevant if i not in self.near],int)
        if len(fresh):
            near=signed_samples(self.c.p[self.t[fresh]].mean(axis=1),self.target_body)<3.+max_displacement
            self.near.update(zip(fresh,near))
        near=np.array([i for i in relevant if self.near[i]],int)
        if not len(near):
            return True
        self.body_checks+=1
        samples=samples_for(near,self.c.flat,self.t,self.source_body)
        if not samples.shape[0]:
            return True
        before=signed_samples(samples@self.c.p,self.target_body)
        after=signed_samples(samples@p,self.target_body)
        return not ((before>=-.1)&(after<-.1)).any() and after.min()>=min(-.1,before.min()-.025)

    def validate(self,p,prior,targets):
        self.audit_checks+=1
        if prior is not self.prior_state:
            self.validated.clear()
            self.prior_state=prior
            self.packed_prior=packed(prior)
        p,prior=packed(p),self.packed_prior
        step = p-prior
        magnitude = np.einsum("ij,ij->i",step,step)
        delta = magnitude>1.e-16
        moved = np.flatnonzero(delta)
        # Failed proposals are reusable only while prior and the pending
        # contacts stay identical. Count cache hits against the search budget.
        token=(moved.tobytes(),p[moved].tobytes(),targets.tobytes()) if len(moved)<512 and len(targets)<512 and np.count_nonzero(magnitude)==len(moved) else None
        if token in self.validated:return self.validated[token]
        changed = np.unique(self.incidence[moved].indices)
        if not len(changed):
            return None,np.empty((0,2),int)
        if np.linalg.norm(p[moved]-self.c.p[moved],axis=1).max()>max_displacement+1.e-8:
            return None,np.empty((0,2),int)
        A=p[self.t[changed]]
        flip=(self.c.normal0[changed]*normal(A)).sum(axis=1)<=0
        if (flip&~self.c.initial_flags[changed]).any():
            return None,np.empty((0,2),int)
        seams=delta[self.seam].any(axis=1)
        edges=self.seam[seams]
        if (np.linalg.norm(p[edges[:,0]]-p[edges[:,1]],axis=1)-self.gap[seams]>.075).any():
            return None,np.empty((0,2),int)
        pairs=self.candidates(changed)
        self.broad_pairs+=len(pairs)
        if len(pairs):
            a,b=p[self.t[pairs]].transpose(1,0,2,3)
            box=(a.min(axis=1)<=b.max(axis=1)).all(axis=1)&(b.min(axis=1)<=a.max(axis=1)).all(axis=1)
            pairs=pairs[box]
            new=pairs[~np.isin(key(pairs),self.before)]
            if len(new):
                a,b=p[self.t[new]].transpose(1,0,2,3)
                new=new[strict_crossing(a,b)]
                if len(new):
                    from gap_trial import exempt
                    inherited=strict_crossing(self.rest[new[:,0]],self.rest[new[:,1]])
                    keep=exempt(self.t,new,inherited.copy())
                    new=new[~keep]
                if len(new):
                    if len(self.validated)<512 and token is not None and len(new)<512:
                        self.validated[token]=(None,new)
                    return None,new
            present=pairs[np.isin(key(pairs),self.before)]
            if len(present):
                _,before_len=segments(prior[self.t[present[:,0]]],prior[self.t[present[:,1]]])
                _,after_len=segments(p[self.t[present[:,0]]],p[self.t[present[:,1]]])
                # Keep nearby sub-threshold contact from growing into a new reportable crossing.
                protected = before_len < .5
                if len(self.protected_hidden):
                    protected |= np.isin(key(present), self.protected_hidden)
                grew=present[protected & (after_len>=.5)]
                if len(grew):
                    return None,grew
        _,lengths=segments(p[self.t[targets[:,0]]],p[self.t[targets[:,1]]])
        remainder=targets[lengths>=.5]
        if len(remainder)>=len(targets):
            return None,np.empty((0,2),int)
        if not self.body_safe(p,changed):
            return None,np.empty((0,2),int)
        return remainder,np.empty((0,2),int)


def directions(c,p,pair):
    a,b=p[c.tri[pair]]
    ea,eb=np.roll(a,-1,axis=0)-a,np.roll(b,-1,axis=0)-b
    naive=np.vstack((normal(a),normal(b),np.cross(ea[:,None],eb).reshape(-1,3)))
    gap,n=separating_axis(np.stack((a,b)))
    ref_gap,ref_n=separating_axis(c.reference[pair])
    d=c.rot[pair]@ref_n
    average=d.mean(axis=0);average/=max(np.linalg.norm(average),1e-12)
    if ref_gap>1e-6 and n@average<0:
        n=-n
    vec=np.vstack((n,average,naive,-naive))
    norm=np.linalg.norm(vec,axis=1)
    vec=vec[norm>1e-9]/norm[norm>1e-9,None]
    if ref_gap>1.e-6:
        vec=vec[(vec@average)>=-.001]
    gap=(a@vec.T).min(axis=0)-(b@vec.T).max(axis=0)
    vec=vec[np.argsort(-gap)]
    unique=[]
    for direction in vec:
        if not unique or np.max(np.array(unique)@direction)<.995:
            unique.append(direction)
    # Exact positive source gap can be below a thousandth of a millimetre.
    gapgoal=np.clip(.2*ref_gap,.00003,.0025)
    return np.asarray(unique[:4]),gapgoal


def patch(c,p,pairs,rings,cap,operator,rep,L,adj,fixed,axis_selector,iterations=70,*,systems=None):
    # One immutable topology per target group. Direction changes affect
    # only the right-hand side, never the constrained patch factorization.
    key = (rings, fixed.tobytes()) if systems is not None else None
    if systems is not None and key in systems:
        a,b,live,free,M,solve = systems[key]
    else:
        idx=c.tri[pairs]
        support=np.unique(operator[idx.ravel()].indices)
        selected=np.zeros(len(rep),bool);selected[support]=True
        # Adjacency is nonnegative. Visit only rows in the patch.
        adj=adj.tocsr()
        nodes=support
        for _ in range(rings):
            selected[adj[nodes].indices]=True
            nodes=np.flatnonzero(selected)
        border=adj[nodes]@(~selected).astype(float)>0.
        free=np.setdiff1d(nodes[~border],fixed)
        a=np.repeat(idx[:,0],3,axis=1).ravel()
        b=np.tile(idx[:,1],(1,3)).ravel()
        M=(operator[a]-operator[b])[:,free].tocsr()
        M.eliminate_zeros()
        live=np.diff(M.indptr)>0
        if not live.any():
            return p
        M=M[live]
        rho=8.
        system=(1.4*L[free][:,free]+(.35+rho)*sparse.eye(len(free))+rho*(M.T@M)).tocsc()
        solve=factorized(system)
        if systems is not None:
            systems[key] = a,b,live,free,M,solve
    axes=np.repeat(np.array([axis_selector(pair,p,'fit') for pair in pairs]),9,axis=0)[live]
    depths=np.einsum('ij,ij->i',p[a[live]]-p[b[live]],axes)
    # Near-coincident linings have far less headroom than an ordinary contact.
    clearance = np.clip(-.1*depths, .0005, .015)
    rho=8.
    gap=np.zeros((len(depths),3));dual=gap.copy()
    update=np.zeros((len(free),3));bounded=update.copy();limit=update.copy()
    transpose = M.T
    for _ in range(iterations):
        update=solve(rho*(transpose@(gap-dual)+bounded-limit))
        v=M@update
        gap=v+dual
        gap+=np.maximum(clearance-depths-np.einsum('ij,ij->i',gap,axes),0.)[:,None]*axes
        dual+=v-gap
        bounded=update+limit
        bounded*=np.minimum(cap/np.maximum(np.linalg.norm(bounded,axis=1),1.e-12),1.)[:,None]
        limit+=update-bounded
    return p+operator[:,free]@bounded


def neighborhoods(c,pairs,operator):
    support=operator[c.tri[pairs].ravel()]
    incidence=sparse.coo_matrix((np.ones(len(support.indices),dtype=np.int32),
        (np.repeat(np.arange(len(pairs)),np.add.reduceat(np.diff(support.indptr),np.arange(0,len(pairs)*6,6))),support.indices)),
        shape=(len(pairs),operator.shape[1])).tocsr()
    network=incidence@incidence.T
    _,labels=connected_components(network,directed=False)
    return [pairs[labels==i] for i in np.unique(labels)]


def contact_decision(native, labels, active):
    """Extend the primary binding to both faces of nearby secondary assemblies."""
    decision = dict(primary_host_zones=[], primary_follower_zones=[], detected_zones=[])
    if not active:
        return decision
    primary = active[0]
    decision.update(primary_host_zones=primary["host_zones"],
                    primary_follower_zones=primary["follower_zones"])
    if len(active) == 1:
        return decision
    primary_faces = native[np.isin(labels, primary["host_zones"] + primary["follower_zones"])]
    secondary = set()
    for group in active[1:]:
        members = group["host_zones"] + group["follower_zones"]
        cells = native[np.isin(labels, members)]
        if not len(cells) or not len(primary_faces):
            continue
        probes = np.concatenate((cells.reshape(-1,3), cells.mean(axis=1)))
        distance, _, _ = closest_surface(probes, primary_faces)
        if (distance <= 8.).any():
            secondary.update(members)
    decision["detected_zones"] = sorted(secondary)
    return decision


def restore_folds(c, active, op, rep, alias, locked, local):
    """Restore a folded sheet from its rest shape before locking its offset for contact.

    Try translation and rigid alignment across the whole neighbourhood. The
    same spatial falloff applies to both sides. Preserve skin and sewn copies.
    """
    p, remaining = c.p, c.targets
    shared_zones = [z for group in active for z in group["host_zones"]+group["follower_zones"]]
    if not shared_zones:
        return p, remaining
    rest_tree = cKDTree(c.rest)
    locked_mask=np.isin(alias,locked)
    for group in sorted(neighborhoods(c, remaining, op),key=len,reverse=True):
        if len(group)<5 or local.audit_checks >= MAX_FOLD_CHECKS:
            break
        labels = c.zone[group]
        if not np.any((labels[:,0] == labels[:,1]) & np.isin(labels[:,0], shared_zones)):
            continue
        best=len(remaining)
        winner=None
        ids=np.unique(c.tri[group])
        delta=(p-c.rest)[ids]
        center=(delta.max(0)+delta.min(0))*.5
        if np.linalg.norm(delta-center,axis=1).max()>9.:
            continue
        near=rest_tree.query_ball_point(c.rest[ids],35.)
        around=np.unique(np.concatenate(near))
        dist=cKDTree(c.rest[ids]).query(c.rest[around])[0]
        origin = c.rest[ids].mean(axis=0)
        x=c.rest[ids]-origin
        u,_,vt=np.linalg.svd(x.T@(p[ids]-p[ids].mean(axis=0)))
        if np.linalg.det(u@vt)<0: u[:,-1]*=-1
        aligned = (c.rest[around]-origin)@(u@vt)+p[ids].mean(axis=0)
        for radius, rigid in ((18.,False),(18.,True),(34.,True),(9.,True),(4.,True),(4.,False),(9.,False),(26.,False),(6.,True),(2.,True),(1.,False),(2.,False),(12.,True)):
            mix=fade(1.-dist/radius)
            step=np.zeros_like(p)
            step[around]=mix[:,None]*(aligned-p[around] if rigid else center-(p-c.rest)[around])
            step=step[rep[alias]]
            step[locked_mask]=0.
            step*=np.minimum(1.,max_displacement/np.maximum(np.linalg.norm(step,axis=1),1.e-12))[:,None]
            for scale in (1.,.96,.85,.6):
                if local.audit_checks >= MAX_FOLD_CHECKS: break
                proposed=p+scale*step
                leftover, conflicts=local.validate(proposed,p,remaining)
                if leftover is not None and len(leftover)<best:
                    best=len(leftover)
                    winner=proposed,leftover
                if not len(conflicts):break
            if best<=len(remaining)-len(group):
                break
        if winner:
            p,remaining=winner
    return p, remaining


def crossing_change_safe(tri, start, end, old, new, stats):
    """Compare the two packed audits, including intersections hidden at the start."""
    previous = old["crossings"][old["exterior"]]
    current = new["crossings"][new["exterior"]]
    exposed = ~np.isin(key(current), key(previous))
    created = ~np.isin(key(new["crossings"]), key(old["crossings"]))
    stats.update(same_regions=not exposed.any(), newly_exposed=int(exposed.sum()),
                 new_intersections=int(created.sum()))
    if created.any() or len(current) >= len(previous):
        return False
    if not exposed.any():
        return True

    # Removing a blocker can reveal a stationary intersection. Measure only
    # audited pairs, without another search or visibility pass.
    def lengths(position, pairs):
        return segments(position[tri[pairs[:, 0]]], position[tri[pairs[:, 1]]])[1]

    before = lengths(start, previous)
    after = lengths(end, current)
    hidden = lengths(start, current[exposed])
    stats.update(exterior_length_before_mm=float(before.sum()),
                 exterior_length_after_mm=float(after.sum()))
    return bool(after.sum() < before.sum() and np.all(after[exposed] <= hidden + 1.e-8))



def repair(mesh, source, features, zones, atlas, before, addresses, links, drape_report, *, include_addresses=False, resume=None):
    def result(p, report, ids):
        return (p, report, ids) if include_addresses else (p, report)
    if not len(addresses["crossings"][addresses["exterior"]]):
        return result(mesh["position"], before, addresses)
    groups = drape_report["shared_groups"]
    c = Contact(mesh, source, zones, addresses, groups, links[2])

    active = drape_report.get("driver", {}).get("draped_groups", [])
    decision = contact_decision(source["sourcePosition"], c.native_zones, active)
    op, rep, alias, binding, secondary_count = contact_binding(source, mesh, c.native_zones, decision, links)
    drape_report["contact_binding"] = dict(decision, secondary_vertices=secondary_count)
    locked = np.unique(alias[c.tri[c.skin]])
    if "waist" in atlas:
        locked = np.union1d(locked, alias[atlas["waist"].ids])
    P=assembly_projection(source,links,c.skin,atlas)
    if P is not None and binding is None:
        op=op@P
        drape_report['contact_binding']['assembly_rows']=int(len(source['assemblySpacing'][0]))
    edges = np.unique(np.sort(alias[c.edges], axis=1), axis=0)
    edges = edges[edges[:,0] != edges[:,1]]
    D = sparse.csr_matrix((np.tile([1., -1.], len(edges)), (np.repeat(np.arange(len(edges)),2), edges.ravel())),
                          shape=(len(edges), len(rep)))
    L = D.T @ D
    adj = abs(L).tocsr()
    adj.setdiag(0)
    adj.eliminate_zeros()
    local = LocalChecks(c, atlas)
    start = perf_counter()
    # Incomplete sheet coverage leaves hidden intersections at the transition.
    # Keep those fixed or clear them together with the exterior patch.
    incomplete = bool(drape_report.get("overlay", {}).get("coupled_fallback"))
    if incomplete:
        local.protected_hidden = np.setdiff1d(local.before, key(c.targets))
    radii = ((1, .9), (2, .45), (3, .9)) if incomplete else ((2, .45), (3, 1.1))
    overlay_retry = (resume is not None and P is not None and binding is None
                     and 'overlayParent' in source)
    if overlay_retry:
        # The ordinary two and three ring repairs have already been tried.
        radii = ((1, .45), (4, 1.1))
    iterations = 50 if incomplete else 70
    initial, remaining = (c.p,c.targets) if resume is not None else restore_folds(c, active, op, rep, alias, locked, local)
    p = initial
    stats = drape_report["contact_search"] = dict(before=before, after_fold_restore=len(remaining), fold_checks=local.audit_checks, check_limit=MAX_CONTACT_CHECKS,
        max_fold_adjustment_mm=float(np.linalg.norm(initial-c.p,axis=1).max(initial=0.)))
    progress=stats["progress"]=[[0,len(remaining)]]
    def stop():
        checks=local.audit_checks
        if checks and checks%640==0 and progress[-1][0]!=checks:
            progress.append([checks,len(remaining)])
        if resume is not None and len(progress)>=3 and progress[-3][1]-progress[-2][1]<2 and progress[-2][1]-progress[-1][1]<2:
            stats["converged"]=True
            return True
        return checks>=MAX_CONTACT_CHECKS
    if resume is not None:
        done=np.isin(key(remaining),resume)
        remaining=remaining[np.argsort(done,kind="stable")]
    for sweep in range(0 if resume is None else 1,4):
        changed = False
        if not len(remaining) or stop():
            break
        # A connected group can contain contacts with incompatible axes.
        # Retry individual pairs once, then rebuild the smaller groups.
        groups = [pair[None,:] for pair in remaining] if sweep == 1 else neighborhoods(c, remaining, op)
        for group in sorted(groups, key=len):
            if stop() or not len(remaining):
                break
            targets = group[np.isin(key(group), key(remaining))]
            if not len(targets):
                continue
            if sweep==1 and resume is None and 'assemblySpacing' in source: stats.setdefault("visited",[]).append(int(key(targets)[0]))
            modes = {}
            systems = {} if len(targets) <= 64 and sweep != 1 else None
            def choose(pair, points, policy):
                address = tuple(pair)
                if address not in modes:
                    best = c.axis(pair, points, policy)
                    other, _ = directions(c, points, pair)
                    modes[address] = np.vstack((best, other))
                return modes[address][min(mode, len(modes[address])-1)]

            found = False
            for mode in range((2, 1, 4, 4)[sweep]):
                for radius, cap in radii:
                    for hold in (None, 0, 1):
                        frozen = op[c.tri[targets[:,hold]].ravel()].indices if hold is not None else np.empty(0,int)
                        fixed = np.union1d(locked, frozen)
                        step = patch(c, p, targets, radius, cap, op, rep, L, adj, fixed, choose, iterations, systems=systems) - p
                        # Only the target triangles participate in this prefilter.
                        target_tri=c.tri[targets]
                        origin=p[target_tri]
                        shifts=step[target_tri]
                        for scale in (1., .4, 1.08, .18, .7):
                            if stop(): break
                            faces = packed(origin+scale*shifts)
                            _, lengths = segments(faces[:,0], faces[:,1])
                            if not (lengths < .5).any():
                                continue
                            proposed = p + scale*step
                            leftover, new = local.validate(proposed, p, remaining)
                            affected = targets
                            for _ in range(3 if scale==1. else 1):
                                if leftover is not None or not 0 < len(new) <= len(targets)+6:
                                    break
                                if stop(): break
                                merged = np.unique(np.vstack((affected, new)), axis=0)
                                if len(merged)==len(affected):
                                    break
                                affected = merged
                                checked = patch(c, p, affected, radius, cap, op, rep, L, adj, fixed, choose, iterations)
                                checked = p + scale*(checked-p)
                                leftover, new = local.validate(checked, p, remaining)
                                if leftover is not None:
                                    proposed = checked
                            if leftover is not None:
                                p, remaining = proposed, leftover
                                found = changed = True
                                break
                        if found or stop(): break
                    if found or stop(): break
                if found or stop(): break
        stats.update(sweeps=sweep+1, checks=local.audit_checks, remaining=len(remaining))
        if not len(remaining) or (not changed and sweep>=2):
            break
    if overlay_retry and not stop() and 0 < len(remaining) <= 128:
        # Try counter-motion across the join first, then move neighbours
        # together. Both directions stay in the assembly constraint space.
        avg = sparse.diags(1/np.maximum(1, np.asarray(adj.sum(1)).ravel())) @ adj
        trial, pending = p, remaining
        for sign in (-1, 1):
            if not len(pending) or stop():
                break
            trial, pending = shorten_contacts(c, trial, pending, op, locked, local, avg, sign)
        if len(pending) < len(remaining) and np.linalg.norm(trial-c.p,axis=1).max() <= .4:
            # Include hidden and sub-threshold segments in the acceptance check.
            def total_length(points):
                left, right = packed(points)[c.tri[c.initial_pairs]].transpose(1,0,2,3)
                return np.maximum(0., segments(left, right)[1]).sum()
            reduction = total_length(c.p) - total_length(trial)
            if reduction > 0:
                stats['segment_reduction_mm'] = float(reduction)
                stats['shortened'] = len(remaining) - len(pending)
                p, remaining = trial, pending
        stats['remaining'] = len(remaining)
        stats['checks'] = local.audit_checks
    stop()
    stats.update(search_seconds=perf_counter()-start, limit_reached=local.audit_checks>=MAX_CONTACT_CHECKS)
    if np.array_equal(p, c.p):
        return result(c.p, before, addresses)
    if binding is not None:
        chosen, addr, full = binding
        drift = np.linalg.norm(((p-initial)[chosen]-addr@(p-initial))[full], axis=1).max(initial=0.)
        stats["binding_drift_mm"] = float(drift)
        if drift >= 1.e-8:
            return result(c.p, before, addresses)
    final = packed(p)
    measured, new = audit({**mesh, "position": final}, source, features, zones, atlas, with_addresses=True)
    safe = crossing_change_safe(c.tri, c.p, final, addresses, new, stats)
    accepted = (safe and measured["exterior_cloth"] <= before["exterior_cloth"] and
                measured["exterior_skin"] == 0 and measured["open_seams"] == 0 and
                measured["orientation_flags"] <= before["orientation_flags"] and
                measured["all_crossings"] <= before["all_crossings"] and
                measured["deepest_body_probe_mm"] <= before["deepest_body_probe_mm"]+.05 and
                new["body_centres"] <= addresses["body_centres"])
    stats.update(accepted=bool(accepted), candidate=measured)
    return result(p, measured, new) if accepted else result(c.p, before, addresses)

def assembly_projection(source,links,skin,atlas):
    """Orthogonal projection of repair deltas onto the original join constraints."""
    if 'assemblySpacing' not in source:return None
    owner,key,_=links
    fixed=np.unique(key[source['triangles'][skin]])
    if 'waist' in atlas:fixed=np.union1d(fixed,key[atlas['waist'].ids])
    v,w=source['assemblySpacing']
    n=len(owner)
    A=sparse.csr_matrix((w.ravel(),(np.repeat(np.arange(len(v)),w.shape[1]),key[v].ravel())),shape=(len(v),n))
    A=A@sparse.diags((~np.isin(np.arange(n),fixed)).astype(float))
    A.eliminate_zeros()
    cols=np.unique(A.indices)
    if not len(cols):return None
    B=A[:,cols]
    G=abs(B).T@abs(B)
    count,labels=connected_components(G,directed=False)
    blocks=[]
    for k in range(count):
        active=np.flatnonzero(labels==k)
        b=B[:,active]
        if len(active)>128:
            # Avoid a dense inverse on a large connected component. Holding
            # its vertices fixed preserves the incoming layer offsets.
            ids=cols[active]
            blocks.append((ids,ids,np.ones(len(ids))))
            continue
        b=b[np.diff(b.indptr)>0].toarray()
        project=np.linalg.pinv(b,rcond=1.e-9)@b
        i,j=np.nonzero(abs(project)>1.e-10)
        blocks.append((cols[active[i]],cols[active[j]],project[i,j]))
    if not blocks:return None
    i,j,val=[np.concatenate(x) for x in zip(*blocks)]
    P=(sparse.eye(n)-sparse.csr_matrix((val,(i,j)),shape=(n,n))).tocsr()
    P.data[abs(P.data)<1.e-10]=0
    P.eliminate_zeros()
    return P


def shorten_contacts(c, p, remaining, op, locked, local, avg, sign):
    # Work in the constrained space. Differentiate segment length at all
    # six triangle corners, then pull the gradients back to shared vertices.
    if not len(remaining) or len(remaining)>128:
        return p, remaining
    faces = c.tri[remaining].reshape(-1,6)
    def lengths(x):
        return np.maximum(0., segments(x[:,:3], x[:,3:])[1])
    x = p[faces]
    current = lengths(x)
    gradient = np.empty_like(x)
    for i in range(6):
        for axis in range(3):
            delta = np.zeros((6,3))
            delta[i,axis] = .0001
            gradient[:,i,axis] = (lengths(x+delta)-lengths(x-delta))/.0002
    for k in np.argsort(current,kind='stable'):
        if local.audit_checks >= MAX_CONTACT_CHECKS:
            break
        if current[k] > 2. or not np.isfinite(gradient[k]).all():
            continue
        sub = op[faces[k]]
        direction = -(sub.T @ gradient[k])
        direction[locked] = 0
        direction += sign * (avg @ direction)
        direction[locked] = 0
        gain = -(gradient[k]*(sub@direction)).sum()
        if gain < 1.e-9:
            continue
        step = op@direction
        magnitude = np.linalg.norm(step,axis=1)
        peak = magnitude.max()
        if peak < 1.e-9:
            continue
        for factor in (1.1, .8, .5, .3, .15):
            trial = p + step*min(.35/peak, factor*current[k]/gain)
            leftover, _ = local.validate(trial, p, remaining)
            if leftover is not None:
                p, remaining = trial, leftover
                break
        if not len(remaining):
            break
    return p, remaining
