"""Analysis-driven contact contours, separate position aliases and smooth rims.

Source boundary relations are established before deformation. Clothing controls
the contour; skin and inward garment copies retain their source offsets. UV,
normal and weight domains are never welded. No garment or anatomy selectors.
"""
import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix,diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve
from garment_topology import weld_garment,native_vertex_ids
from reference_surface import unit
from reconstruction_boundary_curves import normal_guided_tangents,apply_detected_boundary_curves


def edge_samples(mesh,t,edge,face):
    local=[int(np.flatnonzero(t[face]==v)[0]) for v in edge];other=3-sum(local)
    ids=np.flatnonzero(mesh['sourceFace']==face);b=mesh['sourceBarycentric'][ids];on=abs(b[:,:,other])<1e-12
    vertex=mesh['triangles'][ids][on];u=b[:,:,local[1]][on]
    vertex,k=np.unique(vertex,return_index=True);u=u[k];order=np.argsort(u)
    return vertex[order].tolist(),u[order].tolist()


def controls(points,samples,closed,corners):
    points=np.asarray(points,float)
    path=np.r_[points,points[:1]] if closed else points
    if len(points)==2:
        return (2*path[:-1]+path[1:])/3,(path[:-1]+2*path[1:])/3
    knots,tangent,_=normal_guided_tangents(points,samples,closed=closed,validate=False)
    h=np.diff(knots);a=path[:-1]+h[:,None]*tangent[:-1]/3;b=path[1:]-h[:,None]*tangent[1:]/3
    for i in range(len(h)):
        if corners[i]:a[i]=(2*path[i]+path[i+1])/3
        if corners[(i+1)%len(points)]:b[i]=(path[i]+2*path[i+1])/3
        u=np.linspace(0,1,33)[:,None]
        derivative=3*((1-u)**2*(a[i]-path[i])+2*u*(1-u)*(b[i]-a[i])+u**2*(path[i+1]-b[i]))
        if np.min(derivative@(path[i+1]-path[i]))<=0:raise ValueError('Contact contour turns back along a source span')
    return a,b


def bezier(pa,pb,a,b,u):
    u=np.asarray(u)[:,None]
    return (1-u)**3*pa+3*(1-u)**2*u*a+3*(1-u)*u**2*b+u**3*pb


def detect(source,mesh,analysis,tolerance=.01,corner_degrees=75.):
    from garment_analysis import incidence,chains
    from garment_free_rims import detect_free_rims
    v,t=weld_garment(source);inc=incidence(t);parent=mesh['sourceFace']
    skin=np.isin(np.arange(len(t)),np.unique(parent[np.asarray(analysis['skinFace'],int)]))
    cloth=np.array([analysis['materialRoles'][str(int(m))]['role'] in ('cloth','rigid') for m in source['sourceMaterial']])
    boundaries=[(e,h[0]) for e,h in inc.items() if len(h)==1]
    se=[(e,f) for e,f in boundaries if skin[f]];ce=[(e,f) for e,f in boundaries if cloth[f]]
    pairs=[];deferred=[]
    tree=cKDTree(np.array([v[list(e)].mean(0) for e,f in ce])) if ce else None
    for edge,face in se:
        candidates=[];sp=v[list(edge)]
        for i in tree.query_ball_point(sp.mean(0),tolerance) if tree else []:
            other,cf=ce[i];other=np.asarray(other)
            if np.linalg.norm(sp-v[other[::-1]],axis=1).max()<np.linalg.norm(sp-v[other],axis=1).max():other=other[::-1]
            if np.linalg.norm(sp-v[other],axis=1).max()<=tolerance:candidates.append((other,cf))
        if len(candidates)>1:
            deferred.append(dict(skinEdge=list(edge),reason='Multiple source clothing boundary matches'));continue
        if not candidates:continue
        other,cf=candidates[0];si,su=edge_samples(mesh,t,edge,face);ci,cu=edge_samples(mesh,t,other,cf)
        pairs.append(dict(skinEdge=list(edge),clothEdge=other.tolist(),skinFace=int(face),clothFace=int(cf),skinVertex=si,skinParameter=su,clothVertex=ci,clothParameter=cu))
    for edge,hits in inc.items():
        if len(hits)!=2 or not skin[hits].any() or not cloth[hits].any():continue
        sf=next(f for f in hits if skin[f]);cf=next(f for f in hits if cloth[f])
        si,su=edge_samples(mesh,t,edge,sf);ci,cu=edge_samples(mesh,t,edge,cf)
        pairs.append(dict(skinEdge=list(edge),clothEdge=list(edge),skinFace=int(sf),clothFace=int(cf),skinVertex=si,skinParameter=su,clothVertex=ci,clothParameter=cu))
    sn=np.zeros_like(v);cn=np.zeros_like(v)
    np.add.at(sn,t[skin].ravel(),source['sourceNormal'][skin].reshape(-1,3))
    np.add.at(cn,t[cloth].ravel(),source['sourceNormal'][cloth].reshape(-1,3))
    sn/=np.maximum(np.linalg.norm(sn,axis=1),1e-12)[:,None];cn/=np.maximum(np.linalg.norm(cn,axis=1),1e-12)[:,None]
    choices={};addresses={}
    for pair in pairs:
        for sv,cv in zip(pair['skinEdge'],pair['clothEdge']):
            choices.setdefault(sv,set()).add(cv)
        for f,e in [(pair['skinFace'],pair['skinEdge']),(pair['clothFace'],pair['clothEdge'])]:
            for sv,vertex in zip(pair['skinEdge'],e):addresses.setdefault(sv,set()).add((f,int(np.flatnonzero(t[f]==vertex)[0])))
    # Prefer an outward garment copy at position-alias junctions. An actual
    # shared skin/cloth vertex is already a hard attachment and stays master.
    master={sv:max(sorted(cv),key=lambda x:(2. if x==sv else 0.)+float(cn[x]@sn[sv])) for sv,cv in choices.items()}
    lookup={tuple(sorted(p['skinEdge'])):i for i,p in enumerate(pairs)};curves=[]
    for nodes,closed in chains(lookup):
        if len(nodes)<2:continue
        segments=list(zip(nodes,nodes[1:]))+([(nodes[-1],nodes[0])] if closed else [])
        points=v[[master[x] for x in nodes]];corners=np.zeros(len(nodes),bool)
        for j in range(len(nodes)):
            if not closed and j in (0,len(nodes)-1):continue
            before=points[j]-points[j-1];after=points[(j+1)%len(nodes)]-points[j]
            corners[j]=np.degrees(np.arccos(np.clip(before@after/max(np.linalg.norm(before)*np.linalg.norm(after),1e-12),-1,1)))>=corner_degrees
        curves.append(dict(skinNodes=nodes,masterNative=[master[x] for x in nodes],closed=closed,corners=corners.tolist(),
                           pairs=[lookup[tuple(sorted(e))] for e in segments],addresses=[sorted(addresses[x]) for x in nodes]))
    rims,rim_report=detect_free_rims(v,t,source['sourceMaterial'],analysis['materialRoles'],inc,chains,
                                   corner_degrees=corner_degrees,contact_only=True)
    skip=[]
    for pair in pairs:
        for f,edge in [(pair['skinFace'],pair['skinEdge']),(pair['clothFace'],pair['clothEdge'])]:
            local=sorted(int(np.flatnonzero(t[f]==x)[0]) for x in edge)
            skip.append([f,*local])
    for rim in rims:rim['skipFaceEdges']=skip
    native=native_vertex_ids(t,mesh,len(v))
    return dict(version=1,pairs=pairs,curves=curves,rimCurves=rims,sourceToleranceMm=tolerance,cornerDegrees=corner_degrees,
                nativeVertex=native.tolist(),skinNativeFaces=np.flatnonzero(skin).tolist(),deferredPairs=deferred,rimAnalysis=rim_report,transitionWidthMm=20.)


def policy_for(source,mesh,analysis):
    if 'contactContourPolicy' in source:return json.loads(str(source['contactContourPolicy']))
    return analysis.get('contactContours') or detect(source,mesh,analysis)


def contact_spacing(position,policy,spacing):
    """Keep verified skin/cloth aliases coupled through subsequent solves.

    Curve reconstruction establishes one physical contour. A later spacing
    solve must not move its clothing side independently of the skin side.
    Source offsets, UV domains and native anchors remain separate and exact.
    """
    rows=[];seen=set()
    for pair in policy.get('pairs',[]):
        for a,u in zip(pair['skinVertex'],pair['skinParameter']):
            matches=[b for b,v in zip(pair['clothVertex'],pair['clothParameter']) if abs(u-v)<1e-8]
            if len(matches)!=1:continue
            b=matches[0];key=tuple(sorted((int(a),int(b))))
            if a==b or key in seen:continue
            seen.add(key);rows.append([int(a),int(b),int(b),int(b)])
    if not rows:return spacing,dict(pairedSamples=0,verifiedSourceEdges=len(policy.get('pairs',[])))
    vertices=np.asarray(rows,int);weights=np.tile([1.,-1.,0.,0.],(len(rows),1));offset=position[vertices[:,0]]-position[vertices[:,1]]
    joined=dict(vertices=np.r_[spacing['vertices'],vertices],weights=np.r_[spacing['weights'],weights],offset=np.r_[spacing['offset'],offset])
    return joined,dict(pairedSamples=len(rows),verifiedSourceEdges=len(policy['pairs']),sourceOffsetsRetained=True,geometryDomainsWelded=False)


def reconstruct(source,v,t,pn,field,policy):
    result={key:value.copy() for key,value in pn.items()};changed=set();reports=[]
    pairs=policy['pairs']
    for index,curve in enumerate(policy['curves']):
        masters=curve['masterNative'];points=v[masters]
        ns=[[field.sample(np.array([f]),np.eye(3)[k:k+1])[0] for f,k in row] for row in curve['addresses']]
        a,b=controls(points,ns,curve['closed'],curve['corners']);n=len(points)
        for segment,pi in enumerate(curve['pairs']):
            pair=pairs[pi];reversed_edge=pair['skinEdge'][0]!=curve['skinNodes'][segment]
            for face,edge in [(pair['skinFace'],pair['skinEdge']),(pair['clothFace'],pair['clothEdge'])]:
                edge=edge[::-1] if reversed_edge else edge
                ia,ib=[int(np.flatnonzero(t[face]==x)[0]) for x in edge]
                ca=a[segment]+v[edge[0]]-points[segment];cb=b[segment]+v[edge[1]]-points[(segment+1)%n]
                e=tuple(2 if k==ia else 1 if k==ib else 0 for k in range(3));ee=tuple(2 if k==ib else 1 if k==ia else 0 for k in range(3))
                result[e][face]=ca;result[ee][face]=cb;changed.add(face)
        reports.append(dict(curve=index,nativeAnchors=n,closed=curve['closed'],sourcePairs=len(curve['pairs'])))
    if changed:
        ids=np.array(sorted(changed));avg=np.mean([p[ids] for e,p in result.items() if max(e)==2],axis=0)
        result[1,1,1][ids]=avg+(avg-source['sourcePosition'][ids].mean(1))/2
    result,rim_report=apply_detected_boundary_curves(source,v,t,result,field,policy['rimCurves'])
    result,profile_report=coherent_profiles(source,v,t,result,policy)
    return result,dict(pairedCurves=reports,pairedNativeFaces=sorted(changed),contactRims=rim_report,
                       contactProfiles=profile_report,deferredPairs=policy['deferredPairs'],sourceToleranceMm=policy['sourceToleranceMm'])


def coherent_profiles(source,v,t,pn,policy,width=8.):
    """Parallel return/ridge edges retain a common outline's curvature.

    A thin rim is a profile, not a collection of independently curved sheets.
    Match both source endpoints, preserving every native point and the profile
    offsets. Interior diagonals with different endpoints are not continuations.
    """
    from garment_analysis import incidence
    if not policy['pairs']:return pn,dict(edges=0)
    inc=incidence(t);edges=np.array(list(inc));points=v[edges]
    masters=[]
    for pair in policy['pairs']:
        edge=pair['clothEdge'];f=pair['clothFace'];ia,ib=[int(np.flatnonzero(t[f]==x)[0]) for x in edge]
        keys=[tuple(2 if k==a else 1 if k==b else 0 for k in range(3)) for a,b in [(ia,ib),(ib,ia)]]
        line=np.array([(2*v[edge[0]]+v[edge[1]])/3,(v[edge[0]]+2*v[edge[1]])/3])
        masters.append((edge,np.array([pn[k][f] for k in keys])-line))
    # Source material semantics are already established by matched contours.
    cloth_material=set(int(source['sourceMaterial'][p['clothFace']]) for p in policy['pairs'])
    result={k:x.copy() for k,x in pn.items()};changed=set();count=0
    for edge,ep in zip(edges,points):
        candidates=[]
        for master,delta in masters:
            mp=v[master];direct=np.linalg.norm(ep-mp,axis=1).max();reverse=np.linalg.norm(ep[::-1]-mp,axis=1).max()
            distance=min(direct,reverse)
            if distance>=width:continue
            a=ep[1]-ep[0];b=mp[1]-mp[0]
            if abs(a@b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-12)<.95:continue
            candidates.append((distance,delta if direct<=reverse else delta[::-1]))
        if not candidates:continue
        distance,delta=min(candidates,key=lambda x:x[0])
        if distance<policy['sourceToleranceMm']:continue  # Paired controls already exact.
        used=False
        for f in inc[tuple(edge)]:
            if int(source['sourceMaterial'][f]) not in cloth_material:continue
            ia,ib=[int(np.flatnonzero(t[f]==x)[0]) for x in edge]
            for j,(a,b) in enumerate([(ia,ib),(ib,ia)]):
                key=tuple(2 if k==a else 1 if k==b else 0 for k in range(3))
                result[key][f]=(2*v[edge[j]]+v[edge[1-j]])/3+delta[j]
            changed.add(f);used=True
        count+=int(used)
    if changed:
        ids=np.array(sorted(changed));average=np.mean([x[ids] for e,x in result.items() if max(e)==2],axis=0)
        result[1,1,1][ids]=average+(average-source['sourcePosition'][ids].mean(1))/2
    return result,dict(edges=count,nativeFaces=len(changed),profileWidthMm=width,sourceAnchorsRetained=True)


def excluded_samples(w,policy):
    """Only explicitly analyzed, matched source boundary supports are contacts."""
    skin_vertices=set();cloth_vertices=set();skin_edges=set();cloth_edges=set()
    for p in policy.get('pairs',[]):
        for key,vertices,edges in [('skinVertex',skin_vertices,skin_edges),('clothVertex',cloth_vertices,cloth_edges)]:
            ids=p[key];vertices.update(ids);edges.update(tuple(sorted(e)) for e in zip(ids[:-1],ids[1:]))
    def on(vertex,bary,vertices,edges):
        answer=np.zeros(len(vertex),bool)
        for i in range(len(vertex)):
            active=vertex[i][abs(bary[i])>1e-12]
            answer[i]=(len(active)==1 and int(active[0]) in vertices) or (len(active)==2 and tuple(sorted(map(int,active))) in edges)
        return answer
    return skin_vertices,cloth_vertices,skin_edges,cloth_edges,on


def filter_witnesses(w,t,policy):
    if not policy.get('pairs'):return w,0
    sv,cv,se,ce,on=excluded_samples(w,policy)
    skip=on(t[w['skinFace']],w['skinBary'],sv,se)|on(t[w['clothFace']],w['clothBary'],cv,ce)
    # A contact outline is not permission to discard clearance to another
    # garment layer nearby. Only the source-coincident relation is exempt.
    skip &= w['sourceGapMm'] <= policy['sourceToleranceMm']
    return {k:v[~skip] for k,v in w.items()},int(skip.sum())


def conform(source,q,rotation,policy):
    """Fit one target contour and extend its displacement locally on each sheet."""
    if not policy.get('pairs'):
        return q.copy(),np.zeros(len(q),bool),np.zeros(len(q),bool),dict(curves=0,maximumMovementMm=0.)
    t=source['triangles'];p=source['position'];native=np.asarray(policy['nativeVertex']);proposals={};primary=set()
    # Reconstruction already rounds the garment outline from its normal field.
    # Its complete refitted edge is authoritative here; rebuilding it from only
    # native knots can roll a thin return inside out after adaptive refinement.
    for curve in policy['curves']:
        masters=native[np.asarray(curve['masterNative'])];primary.update(map(int,masters));count=len(masters)
        for segment,pi in enumerate(curve['pairs']):
            pair=policy['pairs'][pi];rev=pair['skinEdge'][0]!=curve['skinNodes'][segment]
            ci=np.asarray(pair['clothVertex'],int);cu=np.asarray(pair['clothParameter']);cu=1-cu if rev else cu
            order=np.argsort(cu);ci,cu=ci[order],cu[order]
            ma,mb=masters[segment],masters[(segment+1)%count]
            h0=((1-cu)**2*(1+2*cu))[:,None];h1=(cu*cu*(3-2*cu))[:,None]
            canonical=q[ci]+h0*(q[ma]-q[ci[0]])+h1*(q[mb]-q[ci[-1]])
            edge=np.asarray(pair['clothEdge']);edge=edge[::-1] if rev else edge
            if np.array_equal(native[edge],[ma,mb]):primary.update(map(int,ci))
            for key,param in [('clothVertex','clothParameter'),('skinVertex','skinParameter')]:
                ids=np.asarray(pair[key],int);u=np.asarray(pair[param]);u=1-u if rev else u
                target=np.stack([np.interp(u,cu,canonical[:,k]) for k in range(3)],axis=1)
                edge=np.asarray(pair['clothEdge'] if key=='clothVertex' else pair['skinEdge']);edge=edge[::-1] if rev else edge
                da=p[native[edge[0]]]-p[ma];db=p[native[edge[1]]]-p[mb]
                offset=((1-u)**2*(1+2*u))[:,None]*da+(u*u*(3-2*u))[:,None]*db
                target+=np.einsum('nij,nj->ni',rotation[ids],offset)
                for vertex,value in zip(ids,target):proposals.setdefault(int(vertex),[]).append(value)
    target=q.copy();boundary=np.array(sorted(proposals),int)
    for vertex,values in proposals.items():
        values=np.asarray(values)
        if np.linalg.norm(values-values.mean(0),axis=1).max()>.05:raise ValueError('Inconsistent contact-contour targets at a junction')
        target[vertex]=values.mean(0)
    if primary:
        primary=np.array(sorted(primary),int)
        if np.linalg.norm(target[primary]-q[primary],axis=1).max()>.05:raise ValueError('Contact contour moves its primary garment anchors')
        target[primary]=q[primary]
    from garment_geometry import operator
    L,mass=operator(p,t);edges=np.unique(np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    length=np.linalg.norm(p[edges[:,1]]-p[edges[:,0]],axis=1)
    graph=coo_matrix((np.r_[length,length],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(p),len(p))).tocsr()
    distance=dijkstra(graph,directed=False,indices=boundary,min_only=True,limit=60.)
    known_delta=np.zeros_like(q);known_delta[boundary]=target[boundary]-q[boundary]
    if 'skinNativeFaces' in policy:
        skin_native=np.asarray(policy['skinNativeFaces'],int)
    else:
        # Compatibility with saved analyses: shader/material roles are native
        # domains, independent of the current refinement's vertex count.
        skin_material=np.unique(source['sourceMaterial'][[x['skinFace'] for x in policy['pairs']]])
        skin_native=np.flatnonzero(np.isin(source['sourceMaterial'],skin_material))
    cloth_vertices=np.unique(t[~np.isin(source['sourceFace'],skin_native)])
    initial_cross=np.cross(q[t[:,1]]-q[t[:,0]],q[t[:,2]]-q[t[:,0]])
    attempts=[]
    for width in [policy.get('transitionWidthMm',20.),30.,40.,60.]:
        free=np.flatnonzero((distance<width)&~np.isin(np.arange(len(p)),boundary))
        lf=L[:,free];Q=lf.T@diags(1/mass)@lf+diags(mass[free]/width**4)
        delta=known_delta.copy()
        if len(free):delta[free]=spsolve(Q.tocsc(),-lf.T@((L@known_delta)/mass[:,None]))
        result=q+delta;cross=np.cross(result[t[:,1]]-result[t[:,0]],result[t[:,2]]-result[t[:,0]])
        bad=(np.sum(cross*initial_cross,axis=1)<=0)|(np.linalg.norm(cross,axis=1)<1e-9)
        attempts.append(dict(widthMm=width,reversedOrCollapsed=int(bad.sum())))
        if not bad.any():break
    else:raise ValueError('Contact contour transition folds geometry: '+str(attempts))
    fixed=np.zeros(len(p),bool);fixed[boundary]=True
    changed=np.linalg.norm(delta,axis=1)>1e-8
    skin_vertices=np.unique(t[np.isin(source['sourceFace'],skin_native)])
    skin_transition=np.setdiff1d(skin_vertices[distance[skin_vertices]<width],cloth_vertices)
    return result,fixed,changed,dict(curves=len(policy['curves']),boundaryVertices=len(boundary),transitionVertices=int(changed.sum()),
                                   maximumMovementMm=float(np.linalg.norm(delta,axis=1).max()),maximumBoundaryErrorMm=float(np.linalg.norm(result[boundary]-target[boundary],axis=1).max()),
                                   primaryGarmentAnchorMovementMm=0.,garmentSurfaceMovementMm=float(np.linalg.norm(result[cloth_vertices]-q[cloth_vertices],axis=1).max()) if len(cloth_vertices) else 0.,
                                   contourAuthority='Refitted primary garment edge; source-aligned aliases and skin follow',skinTransitionVertices=skin_transition.tolist(),transitionWidthMm=width,attempts=attempts)
