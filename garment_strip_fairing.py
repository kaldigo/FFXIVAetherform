"""Coupled curve-continuation fits on overlapping intrinsic surface strips.

Strip dimensions are full lengths in final-mesh millimetres. Source normals
provide scalar smoothness evidence, not directions or target positions.
"""
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve
from garment_geometry import operator
from clean_reference import normals
from garment_multiscale_fairing import frame


def strip_average(source,original,triangles,domain_face,reference_normal,current_normal,
                  length=40.,width=10.,broad_radius=60.,broad_limit=.25,correction_fairing=.05):
    if length<=0 or width<=0 or broad_radius<=length/2 or correction_fairing<0:raise ValueError('Invalid strip dimensions/regularization')
    p=np.asarray(source);q=np.asarray(original);t=np.asarray(triangles);domain=np.asarray(domain_face,bool)
    ids=np.unique(t[domain]);index=np.full(len(p),-1,int);index[ids]=np.arange(len(ids));tt=index[t[domain]];pp=p[ids];qq=q[ids]
    normal=normals(qq,tt);ref=np.asarray(reference_normal)[ids];mapped=np.asarray(current_normal)[ids]
    fixed_all=np.zeros(len(p),bool);fixed_all[np.unique(t[~domain])]=True
    all_edges=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1);edge,count=np.unique(all_edges,axis=0,return_counts=True);fixed_all[np.unique(edge[count==1])]=True
    fixed=fixed_all[ids]
    edges=np.unique(np.sort(tt[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    edge_length=np.maximum(np.linalg.norm(qq[edges[:,1]]-qq[edges[:,0]],axis=1),1e-8)
    graph=coo_matrix((np.r_[edge_length,edge_length],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(ids),len(ids))).tocsr()
    L,mass=operator(qq,tt)
    # Detect source-authored curvature ridges near material interfaces. These
    # are native compression/profile features, regardless of garment identity.
    material=np.zeros(len(p),bool);material[np.unique(t[~domain])]=True;material=material[ids]
    join_distance=dijkstra(graph,directed=False,indices=np.flatnonzero(material),min_only=True) if material.any() else np.full(len(ids),np.inf)
    # Normal turning avoids the artificial Laplacian curvature of an open edge.
    source_normal=normals(pp,tt);source_length=np.maximum(np.linalg.norm(pp[edges[:,0]]-pp[edges[:,1]],axis=1),1e-8)
    turning=np.linalg.norm(source_normal[edges[:,0]]-source_normal[edges[:,1]],axis=1)/source_length
    source_curvature=np.zeros(len(ids));degree=np.zeros(len(ids))
    for k in range(2):
        np.add.at(source_curvature,edges[:,k],turning**2);np.add.at(degree,edges[:,k],1.)
    source_curvature=np.sqrt(source_curvature/np.maximum(degree,1.))
    ridge=np.ones(len(ids),bool)
    for a,b in edges:
        if source_curvature[a]<source_curvature[b]:ridge[a]=False
        if source_curvature[b]<source_curvature[a]:ridge[b]=False
    threshold=np.percentile(source_curvature[~fixed],75) if (~fixed).any() else np.inf
    feature=ridge&~fixed&(join_distance<16.)&(source_curvature>threshold)
    fixed|=feature
    distance=dijkstra(graph,directed=False,indices=np.flatnonzero(fixed),min_only=True) if fixed.any() else np.full(len(ids),np.inf)
    transition=max(6.,length/2)
    u=np.clip(distance/transition,0,1);mobility=u*u*(3-2*u);mobility[fixed]=0
    rows=[];cols=[];values=[];rhs=[];rowweight=[];source_detail=[];trial_detail=[];centres=[]
    strip_indices=[];strip_coefficients=[];strip_normals=[];audit_vertex=[];audit_s=[];audit_c=[];audit_weight=[]
    cr=[];cc=[];cv=[];broadrow=0;sample=set(range(0,len(ids),8));row=0;half=length/2
    free=np.flatnonzero(~fixed)
    for start in range(0,len(ids),64):
        batch=np.arange(start,min(start+64,len(ids)));walk=dijkstra(graph,directed=False,indices=batch,limit=broad_radius)
        for i,dist in zip(batch,walk):
            if i in sample:
                use=np.flatnonzero(dist<broad_radius);r=dist[use]/broad_radius;weight=(1-r)**2*mass[use];weight/=weight.sum()
                cr.extend([broadrow]*len(use));cc.extend(use);cv.extend(weight);broadrow+=1
            if fixed[i]:continue
            nearby=np.flatnonzero(dist<np.hypot(half,width/2));d=qq[nearby]-qq[i]
            u,v=frame(normal[i]);x=d@u;y=d@v
            # Approximate signed surface distance along the strip; topology
            # distances reject shortcuts across the gap or disconnected sheets.
            factor=dist[nearby]/np.maximum(np.sqrt(x*x+y*y),1e-8);factor=np.clip(factor,1.,2.)
            for angle in np.arange(6)*np.pi/6:
                along=(x*np.cos(angle)+y*np.sin(angle))*factor
                across=-x*np.sin(angle)+y*np.cos(angle)
                selected=(abs(along)<half)&(abs(across)<width/2)&((normal[nearby]@normal[i])>.5)
                use=nearby[selected];s=along[selected]/half;c=across[selected]/(width/2)
                if len(use)<8 or s.min()>-.65 or s.max()<.65:continue
                w=(.3+.7*np.sin(np.pi*abs(s)/2)**2)*(1-.5*abs(c));w*=mass[use];w/=w.sum()
                # Remove broad normal slope, then compare only residual size.
                trend=np.c_[np.ones(len(use)),s,c];wt=np.sqrt(w)
                source_fit=trend@np.linalg.lstsq(trend*wt[:,None],ref[use]*wt[:,None],rcond=1e-6)[0]
                trial_fit=trend@np.linalg.lstsq(trend*wt[:,None],mapped[use]*wt[:,None],rcond=1e-6)[0]
                rs=float(np.sqrt(np.sum(w*np.sum((ref[use]-source_fit)**2,axis=1))))
                rq=float(np.sqrt(np.sum(w*np.sum((mapped[use]-trial_fit)**2,axis=1))))
                gate=np.clip((rq-rs-np.deg2rad(.25))/max(rq,1e-8),0,1)
                if gate<=0:continue
                # A cubic curve along the strip, with transverse slope removed.
                A=np.c_[np.ones(len(use)),s,s*s,s*s*s,c]
                singular=np.linalg.svd(A*wt[:,None],compute_uv=False)
                if singular[-1]<singular[0]*1e-4:continue
                # centre-value weights reproduce cubic broad curves exactly.
                coeff=np.linalg.pinv(A*wt[:,None],rcond=1e-5)[0]*wt
                if np.abs(coeff).sum()>4:continue # unsupported extrapolation
                local={int(j):-float(a) for j,a in zip(use,coeff)};local[i]=local.get(i,0.)+1.
                jj=np.array(list(local));h=np.array(list(local.values()));n=normal[i]
                residual=float(np.sum(h[:,None]*qq[jj]*n))
                derivative=h*(normal[jj]@n)*mobility[jj]
                rows.extend([row]*len(jj));cols.extend(jj);values.extend(derivative)
                rhs.append(-residual);rowweight.append(mass[i]*gate**2/6.)
                source_detail.append(rs);trial_detail.append(rq);centres.append(i)
                strip_indices.append(jj);strip_coefficients.append(h);strip_normals.append(n);row+=1
                audit_vertex.append(use);audit_s.append(s);audit_c.append(c);audit_weight.append(w)
    J=coo_matrix((values,(rows,cols)),shape=(row,len(ids))).tocsr();C=coo_matrix((cv,(cr,cc)),shape=(broadrow,len(ids))).tocsr()
    w=np.asarray(rowweight);b=np.asarray(rhs);B=[diags(normal[:,k]*mobility) for k in range(3)]
    Q=J.T@diags(w)@J+diags(mass*.025)
    # Couple correction curvature around pins too, including strips whose
    # normal-map gate is inactive. This prevents isolated protected peaks from
    # becoming sharp steps in an otherwise improved strip fit.
    K=L.T@diags(1/mass)@L;smooth_radius=length/10
    Q+=correction_fairing*smooth_radius**4*sum(a.T@K@a for a in B)
    shape_weight=mass.sum()/max(broadrow,1)*20.
    Q+=shape_weight*sum((C@a).T@(C@a) for a in B)
    control=np.zeros(len(ids));control[free]=spsolve(Q[free][:,free].tocsc(),(J.T@(w*b))[free])
    delta=normal*(control*mobility)[:,None]
    cross=lambda v:np.cross(v[tt[:,1]]-v[tt[:,0]],v[tt[:,2]]-v[tt[:,0]])
    original_cross=cross(qq);fraction=1.;reason='full step'
    while fraction>1/128:
        candidate=qq+fraction*delta;candidate[fixed]=qq[fixed];newcross=cross(candidate)
        if np.all(np.sum(newcross*original_cross,axis=1)>0)&np.all(np.linalg.norm(newcross,axis=1)>1e-9) and np.linalg.norm(C@(candidate-qq),axis=1).max()<=broad_limit:break
        fraction*=.5;reason='orientation/broad-shape backoff'
    else:fraction=0.;candidate=qq.copy();reason='no valid step'
    result=q.copy();result[ids]=candidate;move=np.linalg.norm(result-q,axis=1);protected=np.ones(len(p),bool);protected[ids]=fixed
    feature_all=np.zeros(len(p),bool);feature_all[ids]=feature
    # Store strip operators for independent before/after mapped-normal audits.
    offsets=np.r_[0,np.cumsum([len(x) for x in strip_indices])]
    data=dict(protectedVertex=protected,sourceFeatureVertex=feature_all,movementMm=move,skinVertex=ids,mobility=mobility,
              stripOffsets=offsets,stripVertex=np.concatenate(strip_indices) if row else np.array([],int),
              stripCoefficient=np.concatenate(strip_coefficients) if row else np.array([]),stripNormal=np.array(strip_normals).reshape(-1,3),
              sourceNormalDetail=np.asarray(source_detail),trialNormalDetail=np.asarray(trial_detail),stripCentre=np.asarray(centres,int))
    data.update(auditOffsets=np.r_[0,np.cumsum([len(x) for x in audit_vertex])],
                auditVertex=np.concatenate(audit_vertex) if row else np.array([],int),
                auditAlong=np.concatenate(audit_s) if row else np.array([]),auditAcross=np.concatenate(audit_c) if row else np.array([]),
                auditWeight=np.concatenate(audit_weight) if row else np.array([]))
    report=dict(lengthMm=length,widthMm=width,directions=6,transitionMm=transition,correctionFairingRadiusMm=smooth_radius,correctionFairingWeight=correction_fairing,activeStripFits=row,sourceFeatureVertices=int(feature.sum()),acceptedFraction=fraction,acceptance=reason,
                maximumMovementMm=float(move.max()),p95FreeMovementMm=float(np.percentile(move[ids[free]],95)),fixedMaximumMovementMm=float(move[protected].max()),
                broadPatchAverageMovementMaximumMm=float(np.linalg.norm(C@(candidate-qq),axis=1).max()),broadMovementLimitMm=broad_limit,
                weightedStripResidualBefore=float(np.sqrt(np.sum(w*b*b)/max(w.sum(),1e-12))),
                weightedStripResidualAfter=float(np.sqrt(np.sum(w*(J@(fraction*control)-b)**2)/max(w.sum(),1e-12))),
                note='Full 20–40 mm lengths, not radii. Cubic own-surface continuation fits overlap in one coupled solve; source mapped normals supply magnitude gates. Source compression ridge vertices near interfaces stay exact. Strip objective is a surrogate; final mapped-normal and profile quality must be audited.')
    return result,data,report


def audit_normals(data,normal):
    n=np.asarray(normal)[data['skinVertex']];result=[]
    for start,end in zip(data['auditOffsets'][:-1],data['auditOffsets'][1:]):
        ids=data['auditVertex'][start:end];s=data['auditAlong'][start:end];c=data['auditAcross'][start:end];w=data['auditWeight'][start:end]
        A=np.c_[np.ones(len(ids)),s,c];wt=np.sqrt(w);fit=A@np.linalg.lstsq(A*wt[:,None],n[ids]*wt[:,None],rcond=1e-6)[0]
        result.append(np.sqrt(np.sum(w*np.sum((n[ids]-fit)**2,axis=1))))
    return np.asarray(result)
