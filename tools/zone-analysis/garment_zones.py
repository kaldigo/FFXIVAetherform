"""Automatic zone hypotheses on native physical sheets.

This prototype describes source construction; it does not deform or publish fits.
No legacy operation bits, garment names, region masks or AF sizes are inputs.
"""
import gzip
import struct
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import eigsh,spsolve
from zone_surfaces import components,recover
from compare_af_bases import closest_surface
from zone_attachments import detect_features,carrier_hypotheses
from zone_transitions import build_transitions
from zone_structure import discover,shape
from zone_symmetry import detect as detect_symmetry,choose as choose_symmetric,audit_effective,shared_scalar
from zone_carriers import resolve as resolve_carriers


def read_body_map(path):
    with gzip.open(path,'rb') as f:
        if f.read(4)!=b'AFW2':raise ValueError('Expected AFW2 source reference')
        nv,nf,_,_=struct.unpack('<4i',f.read(16))
        p=np.frombuffer(f.read(24*nv),'<f8').reshape(-1,3).copy()
        t=np.frombuffer(f.read(12*nf),'<i4').reshape(-1,3).copy()
    return p[t]


def weighted(values,mass):return np.average(values,axis=0,weights=np.maximum(mass,1e-12))


def deterministic_clusters(features,k,mass):
    centre=weighted(features,mass);seeds=[int(np.argmin(np.sum((features-centre)**2,axis=1)))]
    distance=np.full(len(features),np.inf)
    for _ in range(1,k):
        distance=np.minimum(distance,np.sum((features-features[seeds[-1]])**2,axis=1));seeds.append(int(np.argmax(distance)))
    centres=features[seeds].copy();labels=np.full(len(features),-1)
    for _ in range(80):
        new=np.argmin(np.sum((features[:,None]-centres[None])**2,axis=2),axis=1)
        if np.array_equal(new,labels):break
        labels=new
        for j in range(k):
            mask=labels==j
            if mask.any():centres[j]=weighted(features[mask],mass[mask])
    return labels


def propose_partitions(source,surface,faces,max_zones=6,context=None):
    """Multiscale graph partitions compete with the unsplit physical sheet."""
    yield [faces],dict(method='whole-sheet',resolution=1)
    if len(faces)<12:return
    levels=[]
    if context is not None:
        if context['level'] is not None and context['envelopeFaces'][faces].any():
            domain=np.full(len(source.triangles),2)
            domain[context['envelopeFaces']&(context['height']>=context['level'])]=0
            domain[context['limbFaces']]=1;parts=[]
            for label in np.unique(domain[faces]):
                selected=np.zeros(len(source.triangles),bool);selected[faces[domain[faces]==label]]=True;parts.extend(components(len(selected),surface['pairs'],selected))
            if len(parts)>1:yield sorted(parts,key=lambda f:int(f.min())),dict(method='fitted-envelope-and-independent-layers',resolution=3)
        cloth=context.get('symmetricClothMass')
        if cloth is not None and np.ptp(cloth[faces])>.3:
            for threshold in [.25,.5,.75]:
                domain=(cloth>=threshold).astype(int);parts=[]
                if context['level'] is not None and context['envelopeFaces'][faces].any():domain[(domain==0)&(context['height']<context['level'])]=2
                for label in np.unique(domain[faces]):
                    selected=np.zeros(len(source.triangles),bool);selected[faces[domain[faces]==label]]=True;parts.extend(components(len(selected),surface['pairs'],selected))
                if len(parts)>1:yield sorted(parts,key=lambda f:int(f.min())),dict(method='shared-cloth-ownership-proposal',resolution=3,rigThreshold=threshold)
        limb=context.get('symmetricLimbMass')
        if limb is not None and np.ptp(limb[faces])>.3:
            for threshold in [.4,.6,.8]:
                domain=(limb>=threshold).astype(int)
                if context['level'] is not None and context['envelopeFaces'][faces].any():domain[(domain==0)&(context['height']<context['level'])]=2
                parts=[]
                for label in np.unique(domain[faces]):
                    selected=np.zeros(len(source.triangles),bool);selected[faces[domain[faces]==label]]=True;parts.extend(components(len(selected),surface['pairs'],selected))
                if len(parts)>1:yield sorted(parts,key=lambda f:int(f.min())),dict(method='shared-rig-branch-proposal',resolution=3,rigThreshold=threshold)
        if context['level'] is not None and context['envelopeFaces'][faces].any():levels.append((context['level'],'structural-support-contour'))
        if context['sparseFaces'][faces].any():levels.extend((float(q),'accessory-support-break') for q in np.quantile(context['height'][faces],[.25,.4,.55,.7,.85]))
        for level,reason in levels:
            parts=[]
            upper=context['height'][faces]>=level
            if reason=='structural-support-contour':upper|=context['limbFaces'][faces]
            for side in [upper,~upper]:
                selected=np.zeros(len(source.triangles),bool);selected[faces[side]]=True;parts.extend(components(len(selected),surface['pairs'],selected))
            if len(parts)>1:yield sorted(parts,key=lambda f:int(f.min())),dict(method=reason,resolution=2,heightMm=float(level))
    lookup=np.full(len(source.triangles),-1,int);lookup[faces]=np.arange(len(faces));pair=surface['pairs'];keep=(lookup[pair]>=0).all(1);edges=surface['edges'][keep];pair=lookup[pair[keep]]
    # A real fold can separate a suspended layer even while both sides have
    # identical body weights. Offer coherent fold-bounded regions as proposals;
    # the usual model evidence and merge penalty decide whether to retain them.
    dot=np.sum(surface['normal'][faces][pair[:,0]]*surface['normal'][faces][pair[:,1]],axis=1)
    for degrees in [60.,75.]:
        selected=np.zeros(len(source.triangles),bool);selected[faces]=True
        retained=surface['pairs'][keep][dot>np.cos(np.radians(degrees))]
        parts=components(len(selected),retained,selected)
        if 1<len(parts)<=max(24,4*max_zones):
            yield sorted(parts,key=lambda f:int(f.min())),dict(method='source-fold-boundaries',resolution=len(parts),angleDegrees=degrees)
            # A useful attachment fold must not require accepting every small
            # crease elsewhere on the garment. Compete each substantial region
            # against the remainder, preserving existing support proposals.
            total=surface['area'][faces].sum()
            for region in parts:
                if len(region)<6 or surface['area'][region].sum()<.02*total:continue
                remainder=np.zeros(len(source.triangles),bool);remainder[faces]=True;remainder[region]=False;trial=[region]
                if context is not None and context['level'] is not None and context['envelopeFaces'][faces].any():
                    above=(context['height']>=context['level'])|context['limbFaces']
                    for side in [above,~above]:trial.extend(components(len(remainder),surface['pairs'],remainder&side))
                else:trial.extend(components(len(remainder),surface['pairs'],remainder))
                yield sorted(trial,key=lambda f:int(f.min())),dict(method='individual-fold-region',resolution=len(trial),angleDegrees=degrees)
            if context is not None and context['level'] is not None and context['envelopeFaces'][faces].any():
                above=(context['height']>=context['level'])|context['limbFaces'];combined=[]
                for part in parts:
                    for side in [above[part],~above[part]]:
                        selected=np.zeros(len(source.triangles),bool);selected[part[side]]=True;combined.extend(components(len(selected),surface['pairs'],selected))
                if len(combined)>len(parts):yield sorted(combined,key=lambda f:int(f.min())),dict(method='source-folds-with-support-contour',resolution=len(parts),angleDegrees=degrees)
    weights=source.weights[faces];normals=surface['normal'][faces]
    change=np.sum(np.abs(weights[pair[:,0]]-weights[pair[:,1]]),axis=1)
    angle=1-np.sum(normals[pair[:,0]]*normals[pair[:,1]],axis=1)
    length=np.linalg.norm(source.position[edges[:,0]]-source.position[edges[:,1]],axis=1)
    affinity=np.maximum(length,1e-5)*np.exp(-2*change-.35*angle)
    graph=coo_matrix((np.r_[affinity,affinity],(np.r_[pair[:,0],pair[:,1]],np.r_[pair[:,1],pair[:,0]])),shape=(len(faces),len(faces))).tocsr()
    count=min(max_zones,len(faces)-2)
    try:
        values,basis=eigsh(laplacian(graph,normed=True),k=count,which='SM',v0=np.linspace(.3,1.3,len(faces)),tol=1e-7,maxiter=5000)
    except Exception as error:
        # A coherent whole-sheet hypothesis remains valid if spectral search fails.
        yield [faces],dict(method='whole-sheet-fallback',resolution=1,reason=type(error).__name__);return
    order=np.argsort(values);basis=basis[:,order]
    for k in range(2,count+1):
        embedding=basis[:,1:k].copy();embedding/=np.maximum(np.linalg.norm(embedding,axis=1,keepdims=True),1e-12)
        labels=deterministic_clusters(embedding,k,surface['area'][faces]);parts=[]
        for label in np.unique(labels):
            selected=np.zeros(len(source.triangles),bool);selected[faces[labels==label]]=True
            parts.extend(components(len(selected),surface['pairs'],selected))
        yield sorted(parts,key=lambda p:int(p.min())),dict(method='spectral-coherence',resolution=k)
        if context is not None and context['level'] is not None and context['envelopeFaces'][faces].any():
            above=(context['height']>=context['level'])|context['limbFaces'];combined=[]
            for part in parts:
                for side in [above[part],~above[part]]:
                    selected=np.zeros(len(source.triangles),bool);selected[part[side]]=True;combined.extend(components(len(selected),surface['pairs'],selected))
            if len(combined)>len(parts):yield sorted(combined,key=lambda p:int(p.min())),dict(method='spectral-with-support-contour',resolution=k,heightMm=float(context['level']))


def boundary_for(source,surface,faces,membership,up):
    selected=np.zeros(len(source.triangles),bool);selected[faces]=True;pair=surface['pairs'];cross=selected[pair[:,0]]!=selected[pair[:,1]]
    interface=surface['edges'][cross]
    free=np.asarray([e['vertices'] for e in surface['free'] if selected[e['face']]],int).reshape(-1,2)
    height=source.position@up;vertices=np.unique(surface['triangles'][faces]);lo,hi=height[vertices].min(),height[vertices].max();span=max(float(hi-lo),1e-6)
    # Prefer actual interfaces. Open-edge support is only a weaker hypothesis.
    evidence='zone-continuation';confidence=.65;root_edges=interface
    if not len(root_edges):root_edges=free;evidence='open-boundary-support-candidate';confidence=.3
    if len(root_edges):
        mid=height[root_edges].mean(1);top=mid.max();root_edges=root_edges[mid>=top-.12*span]
    roots=np.unique(root_edges) if len(root_edges) else np.array([],int)
    fraction=float((np.median(height[roots])-lo)/span) if len(roots) else 0.
    chosen_edges={tuple(e) for e in root_edges};other=[]
    for pair_edge,(a,b) in zip(surface['edges'][cross],pair[cross]):
        if tuple(pair_edge) in chosen_edges:other.append(int(b if selected[a] else a))
    return dict(vertices=roots,edges=root_edges,evidence=evidence,confidence=confidence,heightFraction=fraction,interface=interface,free=free,otherFaces=other)


def model_scores(source,surface,faces,support,body_distance,cloth_mass,context=None):
    area=surface['area'][faces];d=body_distance[faces];weights=source.weights[faces]
    # The evidence is aggregated over the entire zone, never converted into
    # independent per-face fit instructions.
    proximity=float(weighted(np.minimum(d/25.,1.)**2,area));contact=float(weighted(d<12.,area))
    articulation=float(weighted(cloth_mass[faces],area));mean=weighted(weights,area)
    dispersion=float(weighted(np.sum((weights-mean)**2,axis=1),area))
    rig_mixture=float(4*weighted((cloth_mass[faces]-articulation)**2,area))
    # A sheet normally blends from body weights at its supports to cloth
    # joints toward the hem. That ordered transition is not mixed behaviour.
    depth=-(source.position[source.triangles[faces]].mean(1)@(context['up'] if context is not None else np.array([0.,1.,0.])))
    centred_depth=depth-float(weighted(depth,area));covariance=float(weighted(centred_depth*(cloth_mass[faces]-articulation),area));depth_variance=float(weighted(centred_depth**2,area))
    ordered_variance=max(0.,covariance)**2/max(depth_variance,1e-12)
    hanging_mixture=max(0.,rig_mixture-4*ordered_variance)
    # Strong, coherent clothing-rig ownership is evidence against direct body
    # following. Mixed rig influence must not turn an entire fitted bodice into
    # a panel merely because it also contains a skirt's joints.
    body=proximity+.18*articulation+.47*articulation**6+.1*dispersion+.35*rig_mixture
    roots=support['vertices'];top=support['heightFraction']
    hanging=.27+.8*max(0,.85-top)+.28*contact-.12*articulation+.35*hanging_mixture
    if not len(roots):hanging=1e6
    if support['evidence']=='open-boundary-support-candidate':hanging+=.1
    normal=surface['normal'][faces];normal_mean=weighted(normal,area)
    plane_defect=float(weighted(1-np.abs(normal@normal_mean),area))
    # Flatness alone does not prove stiffness. Retain a rigid hypothesis as
    # unresolved evidence rather than silently calling flat cloth armour.
    rigid=.3+plane_defect+dispersion
    from zone_rig import bone_families
    families=bone_families(source.bone_names);armor_columns=families['armor'];limb_columns=families['limb']
    limb_mass=float(weighted(weights[:,limb_columns].sum(1),area))
    arm_mass=float(weighted(weights[:,families['arm']].sum(1),area))
    armor_mass=float(weighted(weights[:,armor_columns].sum(1),area))
    # Several arm/hand joints driving a surface are evidence of articulation,
    # even when it sits away from the skin. A geometric upper boundary alone
    # must not replace that distributed rig with a gravity/support driver.
    distributed_arm=arm_mass*(1-articulation)*min(1.,4*dispersion)
    hanging+=.25*distributed_arm
    points=source.position[np.unique(source.triangles[faces])];cov=(points-points.mean(0)).T@(points-points.mean(0))/max(len(points),1);spectrum=np.linalg.eigvalsh(cov)
    elongation=float(np.sqrt(max(spectrum[-1],0)/max(spectrum[-2],1e-8)))
    shell=.12+.25*proximity+.3*articulation+.4*(1-limb_mass)+.25*max(0,1.5-elongation)+.3*max(0,np.linalg.norm(normal_mean)-.55) if limb_mass>.75 else 1e6
    # Explicit armor-driver ownership is evidence that a broad, short plate
    # belongs to an articulated assembly; elongation is not required for it.
    if limb_mass>.75:shell=max(.02,shell-.65*armor_mass)
    descriptor={}
    formed_shell=False
    if context is not None:
        descriptor=shape(source,surface,faces,context)
        formed=context.get('formedPanelFaces',np.zeros(len(source.triangles),bool))
        formed_shell=bool(weighted(formed[faces],area)>.9 and articulation>.5 and contact<.2 and top>.7)
        if formed_shell:shell=min(shell,.06+.04*proximity+.3*dispersion)
        if descriptor['encirclingWrap']:body*=.15;hanging+=.55
        elif context['sparseFaces'][faces].any():
            # Broad 12 mm proximity includes chains resting on a garment.
            # Discount sparse construction only for a genuinely close-fitting
            # surface, using the area's mean clearance rather than patch count.
            clearance=context.get('sparseClearanceMm')
            mean_clearance=float(weighted(d,area)) if clearance is None else float(weighted(clearance[faces],area))
            close_fit=float(np.exp(-(mean_clearance/6.)**4))
            body+=.8*(1-close_fit)*float(weighted(context['sparseFaces'][faces],area))
        if context['level'] is not None:
            envelope=context['envelopeFaces'][faces];upper=context['height'][faces]>=context['level']
            hanging+=2.*float(weighted(envelope&upper,area));body+=1.2*float(weighted(envelope&~upper,area))
    models=sorted([(body,'body-relative'),(hanging,'supported-sheet'),(shell,'articulated-shell')]);cost,chosen=models[0]
    sparse_source=bool(context is not None and weighted(context['sparseFaces'][faces],area)>.9)
    return dict(bodyRelative=float(body),supportedSheet=float(hanging),articulatedShell=float(shell),selectedCost=float(cost),supportFeasible=len(roots)>0,supportOrientationUnderdetermined=len(roots)<3,structuralShape=descriptor,sparseSourceConstruction=sparse_source,rigidShapeCandidate=float(rigid),rigidityIdentifiable=False,formedSupportedPanel=formed_shell,shapeRetention='authored broad panel curvature' if formed_shell else None,selected=chosen,
                evidence=dict(meanBodyDistanceMm=float(weighted(d,area)),bodyContactAreaFraction=contact,clothArticulationMass=articulation,clothRigMixture=rig_mixture,hangingRigResidualMixture=hanging_mixture,limbRigMass=limb_mass,upperLimbRigMass=arm_mass,distributedArmRigEvidence=distributed_arm,armorJointMass=armor_mass,elongation=elongation,weightDispersion=dispersion,topSupportFraction=top),confidence=float((models[1][0]-cost)/(abs(models[1][0])+abs(cost)+1e-9)))


def evaluate_partition(source,surface,parts,body_distance,cloth_mass,up,context=None):
    membership=np.full(len(source.triangles),-1,int)
    for i,faces in enumerate(parts):membership[faces]=i
    records=[];total=sum(float(surface['area'][f].sum()) for f in parts);cost=0.
    for faces in parts:
        # These measurements depend on the source face set, not its numeric
        # label or the other partition proposals. Reuse them within this one
        # source analysis; no saved analysis from another outfit is consulted.
        cache=context.setdefault('_partitionModelCache',{}) if context is not None else None;key=np.asarray(faces,dtype=np.int64).tobytes()
        measured=cache.get(key) if cache is not None else None
        if measured is None:
            support=boundary_for(source,surface,faces,membership,up);scores=model_scores(source,surface,faces,support,body_distance,cloth_mass,context)
            if cache is not None:cache[key]=(support,scores)
        else:support,scores=measured
        cost+=float(surface['area'][faces].sum())/max(total,1e-12)*scores['selectedCost'];records.append((faces,support,scores))
    pair=surface['pairs'];inside=(membership[pair]>=0).all(1);cut=inside&(membership[pair[:,0]]!=membership[pair[:,1]])
    edge=surface['edges'][cut];lengths=np.linalg.norm(source.position[edge[:,0]]-source.position[edge[:,1]],axis=1) if len(edge) else np.array([])
    crease=np.einsum('ij,ij->i',surface['normal'][pair[cut,0]],surface['normal'][pair[cut,1]])
    # Cutting across a smooth sheet needs stronger evidence than retaining an
    # authored attachment fold. Count both lengths for review and calibration.
    weighted_length=float(np.sum(lengths*(.15+.85*np.clip((crease-.25)/.75,0,1))))
    length=float(lengths.sum());complexity=.04*(len(parts)-1)+.06*weighted_length/max(np.sqrt(total),1e-6)
    return cost+complexity,records,dict(dataCost=cost,complexityCost=complexity,cutLengthMm=length,evidenceWeightedCutLengthMm=weighted_length,zones=len(parts))


def merge_compatible(source,surface,parts,body_distance,cloth_mass,up,context=None):
    """Remove proposal boundaries that do not buy a better structural model."""
    score,records,terms=evaluate_partition(source,surface,parts,body_distance,cloth_mass,up,context)
    while len(parts)>1:
        label=np.full(len(source.triangles),-1,int)
        for i,faces in enumerate(parts):label[faces]=i
        pairs=surface['pairs'];inside=(label[pairs]>=0).all(1);touch=sorted(set(tuple(sorted(map(int,p))) for p in label[pairs[inside]] if p[0]!=p[1]))
        best=None
        for a,b in touch:
            mode=records[a][2]['selected']
            if records[b][2]['selected']!=mode:continue
            merged=np.sort(np.r_[parts[a],parts[b]]);trial=[f for i,f in enumerate(parts) if i not in (a,b)]+[merged];trial.sort(key=lambda f:int(f.min()))
            value,rr,tt=evaluate_partition(source,surface,trial,body_distance,cloth_mass,up,context)
            merged_record=next(r for r in rr if len(r[0])==len(merged) and np.array_equal(r[0],merged))
            if merged_record[2]['selected']!=mode or value>=score-1e-9:continue
            if best is None or value<best[0]:best=(value,trial,rr,tt)
        if best is None:break
        score,parts,records,terms=best
    return parts,score,records,terms


def probe_zone(source,surface,faces,support,model,up):
    """Small diagnostic fields; no fitted geometry is emitted or accepted."""
    ids=np.unique(surface['triangles'][faces]);lookup=np.full(len(source.position),-1,int);lookup[ids]=np.arange(len(ids));t=lookup[surface['triangles'][faces]];p=source.position[ids]
    roots=np.intersect1d(ids,support['vertices']);fixed=lookup[roots]
    edges=np.unique(np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    length=np.maximum(np.linalg.norm(p[edges[:,0]]-p[edges[:,1]],axis=1),1e-5);i,j=edges.T
    adjacency=coo_matrix((np.r_[1/length,1/length],(np.r_[i,j],np.r_[j,i])),shape=(len(p),len(p))).tocsr();L=diags(np.asarray(adjacency.sum(1)).ravel())-adjacency
    reference=source.position[np.unique(source.triangles)];origin=reference.mean(0);q=p-origin;radial=q-(q@up)[:,None]*up
    scale=max(float(2*np.linalg.norm(reference-origin,axis=1).max()),1.)
    local=np.exp(-np.sum((q-radial.mean(0))**2,axis=1)/(scale*.18)**2)[:,None]*4*up
    fields={'translation':np.tile([1.7,-.8,.4],(len(p),1)),'broad-expansion':.02*radial,'local-body-variation':local};report={}
    base=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
    for name,target in fields.items():
        delta=target.copy();unsupported=False
        if model=='supported-sheet':
            if not len(fixed):unsupported=True;delta[:]=0
            else:
                free=np.setdiff1d(np.arange(len(p)),fixed)
                if len(free):delta[free]=spsolve(L[free][:,free].tocsc(),-L[free][:,fixed]@target[fixed])
        after=p+delta;normal=np.cross(after[t[:,1]]-after[t[:,0]],after[t[:,2]]-after[t[:,0]])
        nonzero=np.linalg.norm(base,axis=1)>1e-9
        ratio=np.linalg.norm(after[edges[:,1]]-after[edges[:,0]],axis=1)/length
        report[name]=dict(rootErrorMm=float(np.linalg.norm(delta[fixed]-target[fixed],axis=1).max(initial=0)),reversedFaces=int(((np.sum(base*normal,axis=1)<=0)&nonzero).sum()),maximumEdgeStretch=float(np.abs(ratio-1).max(initial=0)),maximumMovementMm=float(np.linalg.norm(delta,axis=1).max(initial=0)),supportMissing=unsupported)
    return report


def analyze(source,body_triangles,up=(0,1,0),max_zones=6,*,infer_body_carriers=True):
    up=np.asarray(up,float).copy()
    if up.shape!=(3,) or not np.isfinite(up).all() or np.linalg.norm(up)<1e-12:raise ValueError('Invalid up direction')
    up/=np.linalg.norm(up);surface=recover(source);centre=source.position[source.triangles].mean(1)
    distance,body_face,bary=closest_surface(centre,body_triangles)
    context=discover(source,surface,body_triangles,distance,up)
    symmetry_pairs,symmetry=detect_symmetry(source,surface,context)
    from zone_rig import bone_families
    families=bone_families(source.bone_names);limb_columns=families['limb']
    context['symmetricLimbMass']=shared_scalar(source.weights[:,limb_columns].sum(1),symmetry_pairs,surface['area'])
    # Source rig semantics are evidence only, not zone boundaries or a body target.
    articulated=families['cloth'];cloth_mass=source.weights[:,articulated].sum(1)
    context['symmetricClothMass']=shared_scalar(cloth_mass,symmetry_pairs,surface['area'])
    labels=np.full(len(source.triangles),-1,int);zones=[];hypotheses=[];work=[]
    for sheet_id,faces in enumerate(surface['sheets']):
        if source.skin[faces].all():
            chosen=[(faces,dict(vertices=np.array([],int),edges=np.empty((0,2),int),evidence='native-skin',confidence=1.,heightFraction=0.,interface=np.empty((0,2),int),free=np.empty((0,2),int)),dict(selected='skin',confidence=1.))]
        else:
            candidates=[]
            for parts,method in propose_partitions(source,surface,faces,max_zones,context):
                parts,score,records,terms=merge_compatible(source,surface,parts,distance,cloth_mass,up,context)
                penalty=0.
                for ff,support,scores in records:
                    probes=probe_zone(source,surface,ff,support,scores['selected'],up)
                    failure=max((r['reversedFaces']/len(ff)+max(0,r['maximumEdgeStretch']-.25) for r in probes.values()),default=0.)
                    penalty+=float(surface['area'][ff].sum()/max(surface['area'][faces].sum(),1e-12))*failure
                terms['probePenalty']=penalty;candidates.append((score+penalty,records,method,terms))
            candidates.sort(key=lambda c:(c[0],c[3]['zones'],c[2]['resolution']));candidates=[list(c) for c in candidates]
            work.append(dict(sheet=sheet_id,faces=faces,candidates=candidates));continue
        work.append(dict(sheet=sheet_id,faces=faces,chosen=chosen))
    selections,symmetry_selection=choose_symmetric(source,surface,work,symmetry_pairs);symmetry['selection']=symmetry_selection
    for row in work:
        sheet_id=row['sheet']
        if row.get('candidates'):
            candidates=row['candidates'];best=candidates[selections[sheet_id]];chosen=best[1]
            hypotheses.append(dict(sheet=sheet_id,selectedScore=float(best[0]),symmetrySelected=selections[sheet_id]!=0,alternatives=[dict(score=float(c[0]),**c[2],**c[3]) for c in candidates]))
        else:chosen=row['chosen']
        for faces,support,scores in chosen:
            zid=len(zones);labels[faces]=zid;model=scores['selected']
            support_record=dict(kind=support['evidence'],confidence=support['confidence'],heightFraction=support['heightFraction'],vertices=support['vertices'].tolist(),edges=support['edges'].tolist(),points=source.position[support['vertices']].tolist(),otherSourceFaces=support.get('otherFaces',[]))
            if model=='articulated-shell':
                mean=weighted(source.weights[faces],surface['area'][faces]);support_record['driver']='source-rig-chain';support_record['boneMass']={n:float(v) for n,v in zip(source.bone_names,mean) if v>.01}
                if scores.get('formedSupportedPanel'):support_record.update(shapeRetention='authored broad panel curvature',materialRigidityInferred=False)
            probe={} if model=='skin' else probe_zone(source,surface,faces,support,model,up)
            zones.append(dict(id=zid,sheet=sheet_id,model=model,sourceFaces=faces.tolist(),areaMm2=float(surface['area'][faces].sum()),models=scores,support=support_record,probes=probe,uncertain=bool(scores.get('confidence',0)<.12 or scores.get('selectedCost',0)>.65 or (model=='supported-sheet' and (support['confidence']<.5 or scores.get('supportOrientationUnderdetermined',False))))))
    for zone in zones:
        zone['support']['neighbourZones']=sorted(set(int(labels[f]) for f in zone['support']['otherSourceFaces'] if labels[f]>=0 and labels[f]!=zone['id']))
    interfaces=[];pair=surface['pairs'];cross=labels[pair[:,0]]!=labels[pair[:,1]]
    for f,g,edge in zip(pair[cross,0],pair[cross,1],surface['edges'][cross]):interfaces.append(dict(zones=[int(labels[f]),int(labels[g])],vertices=edge.tolist(),points=source.position[edge].tolist(),kind='continuous-surface-transition',attachmentProven=False))
    attachments=[]
    for i,row in enumerate(surface['attachments']):
        row=dict(row,id=i,zones=[int(labels[f]) for f in row['faces']]);attachments.append(row)
    features,attachment_audit=detect_features(source,surface,labels)
    carrier_audit=carrier_hypotheses(source,zones,features)
    carrier_relations,resolved_carrier_audit=resolve_carriers(source,surface,zones,labels,body_triangles=body_triangles if infer_body_carriers else None)
    symmetry['effectiveAudit']=audit_effective(zones,labels,symmetry_pairs,surface)
    transitions,support_weight=build_transitions(source,surface,labels,zones)
    summary=dict(schema=1,kind='af-zone-analysis-prototype',sourceHash=source.source_hash,snapshotHash=source.snapshot_hash,materialMetadataHash=source.material_metadata_hash,structuralFeatures=context['features'],symmetry=symmetry,confidenceKind='uncalibrated relative model preference, not a statistical probability',sourceFaces=len(labels),activeFaces=int(surface['active'].sum()),zones=zones,hypotheses=hypotheses,attachments=attachments,attachmentFeatures=features,attachmentAudit=attachment_audit,carrierAudit=carrier_audit,carrierRelations=carrier_relations,resolvedCarrierAudit=resolved_carrier_audit,interfaces=interfaces,transitions=transitions,
                 surfaceRecovery=dict(sheets=len(surface['sheets']),recoveredSeamEdges=len(surface['seams']),ambiguousCoincidentBoundaries=surface['ambiguous'],nonmanifoldEdges=surface['nonmanifold']),
                 invariants=dict(legacyBehaviourLabelsUsed=False,sourcePositionsModified=False,fitGenerated=False,requiresManualLabels=False),limitations=['rigidity cannot be established from flatness alone','open-edge supports are hypotheses, not proven attachments','probe results are local structural diagnostics, not animation or fit acceptance'])
    return summary,dict(position=source.position,triangles=source.triangles,physicalTriangles=surface['triangles'],zone=labels,bodyDistanceMm=distance,sourceMesh=source.face_mesh,sourceFirstIndex=source.face_first,skin=source.skin,area=surface['area'],transitionSupportWeight=support_weight)
