"""Attribute-aware fitted-gear reduction with exact retained sample provenance."""
import json,subprocess
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from reference_surface import areas,unit
from clean_reference import normals

def stats(x):
    x=np.asarray(x);return dict(count=len(x),maximum=float(x.max()) if len(x) else 0.,p95=float(np.percentile(x,95)) if len(x) else 0.,rms=float(np.sqrt(np.mean(x*x))) if len(x) else 0.)

def lineage_features(high,analysis):
    """Lift original analyzed seam/profile lines, including their added samples."""
    locked=np.zeros(len(high['position']),bool)
    if analysis is None:return locked,dict(analyzedFeatureVertices=0,nativeUvAndProfileEdges=0)
    if not np.array_equal(np.asarray(analysis['nativeVertices']),high['sourceNativeVertex']):raise ValueError('Garment analysis uses a different native vertex lineage')
    locked[np.asarray(analysis['featureVertices'],int)]=True
    from garment_topology import weld_garment
    v,t=weld_garment(high);edges=[tuple(e) for e in analysis.get('uvSeamNativeEdges',[])];rigid=set(analysis.get('rigidNativeFaces',[]));material=high['sourceMaterial'];roles=analysis['materialRoles']
    if analysis.get('sharpNativeEdges'):
        from garment_analysis import incidence
        inc=incidence(t)
        for e in analysis['sharpNativeEdges']:
            if any(f in rigid or roles[str(int(material[f]))]['role'] in ('skin','rigid') for f in inc[tuple(e)]):edges.append(tuple(e))
    if edges:
        n=len(v);edges=np.unique(np.sort(np.asarray(edges,int),axis=1),axis=0);keys=edges[:,0]*n+edges[:,1];parent=high['sourceFace'];bc=high['sourceBarycentric']
        for zero in range(3):
            e=np.sort(t[parent][:,[(zero+1)%3,(zero+2)%3]],axis=1);select=np.isin(e[:,0]*n+e[:,1],keys);on=(abs(bc[:,:,zero])<1e-10)&select[:,None];locked[high['triangles'][on]]=True
    return locked,dict(analyzedFeatureVertices=len(analysis['featureVertices']),nativeUvAndProfileEdges=len(edges),liftedOriginalLineVertices=int(locked.sum()))

def physical_features(high,mesh,attachments=None,sharp_degrees=40.,analysis=None,extra_locked=()):
    p=mesh['position'];t=mesh['triangles'];edges=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
    unique,inv,count=np.unique(edges,axis=0,return_inverse=True,return_counts=True);order=np.argsort(inv,kind='stable');start=np.r_[0,np.cumsum(count)[:-1]];both=np.flatnonzero(count==2);faces=np.repeat(np.arange(len(t)),3)
    q=p[t];fn=unit(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]));angle=np.sum(fn[faces[order[start[both]]]]*fn[faces[order[start[both]+1]]],axis=1)
    sharp=unique[both[angle<np.cos(np.radians(sharp_degrees))]]
    locked=np.zeros(len(p),bool);border=np.unique(unique[count==1]);locked[border]=True
    locked[np.asarray(high.get('sourceNativeVertex',[]),int)]=True
    locked[np.unique(sharp)]=True
    if attachments is not None and 'contactFixedVertex' in attachments:locked|=attachments['contactFixedVertex'].astype(bool)
    original_lines,line_report=lineage_features(high,analysis);locked|=original_lines
    vn=normals(p,t);baseline=np.sum(fn*unit(vn[t].sum(1)),axis=1)<=0;locked[np.unique(t[baseline])]=True
    locked[np.asarray(extra_locked,int)]=True
    graph=coo_matrix((np.ones(len(unique)*2),(np.r_[unique[:,0],unique[:,1]],np.r_[unique[:,1],unique[:,0]])),shape=(len(p),len(p))).tocsr();_,component=connected_components(graph,directed=False)
    return locked,component,dict(lockedGeometryVertices=int(locked.sum()),openBoundaryVertices=len(border),sharpFeatureEdges=len(sharp),sharpAngleDegrees=sharp_degrees,originalLines=line_report,existingOrientationFacesPreserved=int(baseline.sum()),additionalQualityVertices=len(extra_locked))

def prepare_vertices(high,mesh,attachments=None,analysis=None,extra_locked=()):
    p=mesh['position'];t=mesh['triangles'];flat=t.ravel();material=high['sourceMaterial'][high['sourceFace']];part=high['sourceMesh'][high['sourceFace']]
    locked,component,feature_report=physical_features(high,mesh,attachments,analysis=analysis,extra_locked=extra_locked)
    _,group=np.unique(mesh['group'],return_inverse=True)
    # Tiny arithmetic differences are de-duplicated, true corner UV seams stay split.
    key=np.c_[flat,np.repeat(material,3),np.repeat(part,3),np.repeat(group,3),np.rint(mesh['uv'].reshape(-1,2)*1e7).astype(np.int64),np.rint(high['uv'].reshape(-1,2)*1e7).astype(np.int64)]
    submesh=high.get('sourceSubmesh',np.full(len(high['sourceMesh']),-1,int))[high['sourceFace']]
    shape=high.get('sourceShapeFace',np.full(len(high['sourceMesh']),-1,int))[high['sourceFace']]
    key=np.c_[key,np.repeat(submesh,3),np.repeat(shape,3)]
    _,first,inverse=np.unique(key,axis=0,return_index=True,return_inverse=True);v=flat[first];tri=inverse.reshape(-1,3)
    w=mesh['weights'].reshape(-1,mesh['weights'].shape[-1])[first]
    # Weight domains are kept exact; do not silently weld incompatible skinning.
    if not np.allclose(w[inverse].reshape(mesh['weights'].shape),mesh['weights'],atol=1e-7):raise ValueError('A geometric/UV vertex contains different movement-weight domains')
    uv=mesh['uv'].reshape(-1,2)[first];suv=high['uv'].reshape(-1,2)[first];n=normals(p,t)[v]
    active=np.flatnonzero((w>1e-9).any(0));movement=w[:,active]
    if len(active)>8:
        _,vectors=np.linalg.eigh(movement.T@movement);movement=movement@vectors[:,-8:]
    attr=np.c_[n,uv,suv,movement];attribute_weights=[.5]*3+[1.]*4+[.1]*movement.shape[1]
    domain=np.c_[material[first//3],part[first//3],group[first//3],component[v],submesh[first//3],shape[first//3]]
    report=dict(**feature_report,inputAttributeVertices=len(first),inputGeometryVertices=len(p),uvDeduplicationTolerance=1e-7,fullWeightLanes=w.shape[1],weightMetricLanes=movement.shape[1],movementDataRetargeted=False)
    return dict(position=p[v],triangles=tri,uv=uv,shadingUv=suv,weights=w,normal=n,originalVertex=v,originalCorner=first,material=material[first//3],part=part[first//3],group=mesh['group'][first//3],component=component[v],submesh=submesh[first//3],shapeDomain=shape[first//3],domain=domain,locks=locked[v].astype(np.uint8),attributes=attr,attributeWeights=attribute_weights),report

class LocalReductionFailure(ValueError):
    def __init__(self,reason,vertices):
        super().__init__(reason)
        self.vertices=np.unique(np.asarray(vertices,int))


def invalid_normal_vertices(position,triangles):
    """Locate bad triangle fans before normal normalization can abort recovery."""
    q=position[triangles];cross=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);length=np.linalg.norm(cross,axis=1)
    bad=set(triangles[length<1e-12].ravel().tolist());face=cross/np.maximum(length[:,None],1e-300)
    total=np.zeros_like(position)
    for k in range(3):
        a=q[:,(k+1)%3]-q[:,k];b=q[:,(k+2)%3]-q[:,k];la=np.linalg.norm(a,axis=1);lb=np.linalg.norm(b,axis=1)
        bad.update(triangles[(la<1e-12)|(lb<1e-12)].ravel().tolist())
        angle=np.arccos(np.clip(np.sum((a/np.maximum(la[:,None],1e-300))*(b/np.maximum(lb[:,None],1e-300)),axis=1),-1,1))
        np.add.at(total,triangles[:,k],face*angle[:,None])
    bad.update(np.flatnonzero(np.linalg.norm(total,axis=1)<1e-12).tolist())
    return np.array(sorted(bad),int)


def simplify(high,mesh,af,density_groups,work,attachments=None,error_mm=1.25,analysis=None,extra_locked=()):
    """Retain local feature fans when backend position locks are insufficient."""
    work=Path(work);extra=np.asarray(extra_locked,int);history=[];seeds=np.array([],int)
    for attempt in range(10):
        folder=work if attempt==0 else work/('retry-'+str(attempt+1))
        try:
            reduced,report=_simplify_once(high,mesh,af,density_groups,folder,attachments,error_mm,analysis,extra)
            report['localTopologyRepairs']=history
            return reduced,report
        except LocalReductionFailure as error:
            seeds=np.union1d(seeds,error.vertices)
            ring=np.unique(mesh['triangles'][np.isin(mesh['triangles'],seeds).any(1)])
            # An adjacent collapse can otherwise destroy the newly retained
            # fan from its far side on the next pass.
            ring=np.unique(mesh['triangles'][np.isin(mesh['triangles'],ring).any(1)])
            update=np.union1d(extra,ring)
            if np.array_equal(extra,update):
                seeds=ring
                ring=np.unique(mesh['triangles'][np.isin(mesh['triangles'],seeds).any(1)])
                update=np.union1d(extra,ring)
            history.append(dict(attempt=attempt+1,reason=str(error),failedGeometryVertices=error.vertices.tolist(),protectedVertices=len(update)))
            (work/'local-topology-recovery.json').write_text(json.dumps(history,indent=2)+'\n')
            if np.array_equal(extra,update):raise
            extra=update
    raise ValueError('Local reduction topology recovery exhausted: '+str(history))


def _simplify_once(high,mesh,af,density_groups,work,attachments=None,error_mm=1.25,analysis=None,extra_locked=()):
    work=Path(work);work.mkdir(parents=True,exist_ok=False);data,features=prepare_vertices(high,mesh,attachments,analysis,extra_locked)
    sel=np.ones(len(af['triangles']),bool) if density_groups is None else np.isin(af['group'],density_groups)
    if not sel.any():raise ValueError('Missing AF density region')
    mean=float(areas(af['position'][af['triangles'][sel]]).mean());high_area=float(areas(mesh['position'][mesh['triangles']]).sum());target=max(1,round(high_area/mean))
    data['position'].astype('<f4').tofile(work/'positions.f32');data['triangles'].astype('<u4').tofile(work/'indices.u32');data['attributes'].astype('<f4').tofile(work/'attributes.f32');data['locks'].tofile(work/'locks.u8')
    # The backend accepts a reduction target no larger than its input. Coarser
    # working meshes retain their existing samples instead of being subdivided.
    (work/'input.json').write_text(json.dumps(dict(targetTriangles=min(target,len(mesh['triangles'])),errorMm=error_mm,attributeWeights=data['attributeWeights']),indent=2)+'\n')
    bridge=Path(__file__).parent/'tools/density-reduction/simplify.mjs';subprocess.run(['node',str(bridge),str(work.resolve())],check=True)
    indices=np.fromfile(work/'indices-reduced.u32','<u4').astype(int).reshape(-1,3);kept,remap=np.unique(indices,return_inverse=True);tri=remap.reshape(-1,3)
    if np.any(np.ptp(data['domain'][indices],axis=1)):raise ValueError('Simplifier crossed a material, part or disconnected surface domain')
    corner=data['originalCorner'][kept];vertex=data['originalVertex'][kept];q=data['position'][kept]
    used=np.zeros(len(data['position']),bool);used[kept]=True
    geom,canonical=np.unique(vertex,return_inverse=True)
    missing=data['originalVertex'][(data['locks']!=0)&~used]
    bad_normals=geom[invalid_normal_vertices(mesh['position'][geom],canonical[tri])]
    if len(missing) or len(bad_normals):
        raise LocalReductionFailure('Reduced fan loses protected vertices or has undefined normals',np.union1d(missing,bad_normals))
    out=dict(position=q,triangles=tri,uv=data['uv'][kept][tri],weights=data['weights'][kept][tri],boneNames=mesh['boneNames'],group=data['group'][indices[:,0]],material=data['material'][indices[:,0]],sourcePart=data['part'][indices[:,0]],surfaceComponent=data['component'][indices[:,0]],shadingSourceUv=data['shadingUv'][kept][tri],sourceHighVertex=vertex,sourceHighCorner=corner,lockedVertex=data['locks'][kept].astype(bool))
    out['cornerNativeFace']=high['sourceFace'][corner[tri]//3];out['cornerNativeBarycentric']=high['sourceBarycentric'][corner[tri]//3,corner[tri]%3]
    out['nativeSubmesh']=data['submesh'][indices[:,0]];out['nativeShapeDomain']=data['shapeDomain'][indices[:,0]]
    # Rebuild smooth geometry normals across UV copies, retaining source sheet domains.
    out['normal']=normals(mesh['position'][geom],canonical[tri])[canonical[tri]]
    low_area=float(areas(q[tri]).sum());before=mesh['position'][mesh['triangles']];all_n=normals(mesh['position'],mesh['triangles']);high_n=all_n[vertex];qn=unit(np.cross(q[tri[:,1]]-q[tri[:,0]],q[tri[:,2]]-q[tri[:,0]]));guide=unit(high_n[tri].sum(1));flags=np.flatnonzero(np.sum(qn*guide,axis=1)<=0)
    high_fn=unit(np.cross(before[:,1]-before[:,0],before[:,2]-before[:,0]));baseline_flags=int((np.sum(high_fn*unit(all_n[mesh['triangles']].sum(1)),axis=1)<=0).sum())
    report=dict(features=features,backend=json.loads((work/'backend-report.json').read_text()),highVertices=len(mesh['position']),highTriangles=len(mesh['triangles']),reducedVertices=len(q),reducedTriangles=len(tri),targetTriangles=target,afMeanTriangleAreaMm2=mean,measuredAFDensityFactor=len(tri)/low_area*mean,triangleReductionFraction=1-len(tri)/len(mesh['triangles']),surfaceAreaRatio=low_area/high_area,retainedPositionMaximumErrorMm=float(np.linalg.norm(q-mesh['position'][vertex],axis=1).max()),retainedUvMaximumError=float(abs(out['uv']-mesh['uv'].reshape(-1,2)[corner][tri]).max()),retainedWeightMaximumError=float(abs(out['weights']-mesh['weights'].reshape(-1,mesh['weights'].shape[-1])[corner][tri]).max()),lockedVerticesRetained=True,minimumTriangleAreaMm2=float(areas(q[tri]).min()),orientationFlagFaces=flags.tolist(),highOrientationFlagsAgainstSmoothNormals=baseline_flags,orientationFlagInterpretation='Face normal versus interpolated smooth normals; includes sharp returns and existing folds. Counts are not a proof of new inverted topology.',movementDataRetargeted=False,normalMapsBakedIntoGeometry=False)
    def keys(triangles):
        n=len(mesh['position']);e=np.sort(triangles.astype(np.int64),axis=1);return (e[:,0]*n+e[:,1])*n+e[:,2]
    old_keys=keys(mesh['triangles']);new_keys=keys(vertex[tri]);baseline_mask=np.sum(high_fn*unit(all_n[mesh['triangles']].sum(1)),axis=1)<=0
    missing_returns=baseline_mask&~np.isin(old_keys,new_keys)
    if missing_returns.any():raise LocalReductionFailure('An existing flagged return triangle was altered instead of preserved',mesh['triangles'][missing_returns])
    report['novelOrientationFlagFaces']=flags[~np.isin(new_keys[flags],old_keys)].tolist();report['existingOrientationTrianglesRetained']=True
    if report['novelOrientationFlagFaces']:
        raise LocalReductionFailure('Reduced fan introduces a new orientation return',vertex[tri[np.asarray(report['novelOrientationFlagFaces'],int)]])
    report['orientationFlagInterpretation']='Face normal versus interpolated smooth normals. Existing flagged source triangles remain unchanged; novel locations trigger local quality protection.'
    return out,report

def movement_targets(reduced,binding,af,atlas_triangles):
    if not np.array_equal(af['triangles'],atlas_triangles):raise ValueError('AF movement reference does not match the binding atlas')
    vertex=reduced['sourceHighVertex'];f=binding['bodyFace'][vertex];b=binding['bodyBary'][vertex];w=np.einsum('ni,nib->nb',b,af['weights'][f])
    if np.min(w)<-1e-9 or not np.allclose(w.sum(1),1,atol=1e-8):raise ValueError('Invalid AF target weights')
    return dict(afTargetFace=f,afTargetBarycentric=b,afTargetWeights=w,afBoneNames=af['boneNames'],afTargetPosition=np.einsum('ni,nij->nj',b,af['position'][af['triangles'][f]]),sourceHighVertex=vertex,method=np.array('Exact retained AF body-binding anchors; guide for later movement conversion, not applied to gear weights'))

def surface_distances(points,triangles,chunk=128):
    """Exact nearest distances; radius bins keep long triangles from bloating searches."""
    from compare_af_bases import point_triangle
    if not len(triangles):raise ValueError('Missing comparison surface')
    c=triangles.mean(1);radius=np.linalg.norm(triangles-c[:,None],axis=2).max(1);lo=triangles.min(1);hi=triangles.max(1);tree=cKDTree(c)
    bins=np.ceil(np.log2(np.maximum(radius,1e-6))).astype(int);groups=[]
    for label in np.unique(bins):
        ids=np.flatnonzero(bins==label);groups.append((ids,cKDTree(c[ids]),float(radius[ids].max())))
    result=[]
    for start in range(0,len(points),chunk):
        p=points[start:start+chunk];_,near=tree.query(p,k=min(8,len(c)))
        if near.ndim==1:near=near[:,None]
        best=point_triangle(p[:,None],triangles[near])[0].min(1)
        for ids,local,r in groups:
            neighbors=local.query_ball_point(p,best+r+1e-8);rows=np.repeat(np.arange(len(p)),[len(x) for x in neighbors])
            if not len(rows):continue
            faces=ids[np.concatenate(neighbors).astype(int)];aabb=np.maximum(np.maximum(lo[faces]-p[rows],p[rows]-hi[faces]),0);use=np.linalg.norm(aabb,axis=1)<=best[rows]+1e-8;rows=rows[use];faces=faces[use]
            if len(rows):np.minimum.at(best,rows,point_triangle(p[rows],triangles[faces])[0])
        result.append(best)
    return np.concatenate(result) if result else np.zeros(0)

def geometry_audit(high,mesh,reduced,max_faces=6000):
    """Bidirectional deterministic samples, separated by material, part and sheet."""
    _,component,_=physical_features(high,mesh);t=mesh['triangles'];q=mesh['position'][t];low=reduced['position'][reduced['triangles']]
    mat=high['sourceMaterial'][high['sourceFace']];part=high['sourceMesh'][high['sourceFace']]
    keys=np.c_[mat,part,component[t[:,0]]];low_keys=np.c_[reduced['material'],reduced['sourcePart'],reduced['surfaceComponent']]
    bary=np.array([[1/3]*3,[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]])
    all_high=[];all_low=[];regions=[];bad_high=[];bad_low=[]
    for key in np.unique(keys,axis=0):
        hf=np.flatnonzero(np.all(keys==key,axis=1));lf=np.flatnonzero(np.all(low_keys==key,axis=1))
        if not len(lf):raise ValueError('Simplification removed an entire surface domain')
        budget=max(4,round(max_faces*len(hf)/len(t)));hs=hf[np.unique(np.linspace(0,len(hf)-1,min(len(hf),budget),dtype=int))];ls=lf[np.unique(np.linspace(0,len(lf)-1,min(len(lf),budget),dtype=int))]
        hp=np.einsum('ci,fij->fcj',bary,q[hs]).reshape(-1,3);lp=low[ls].mean(1)
        hdist=surface_distances(hp,low[lf]);ldist=surface_distances(lp,q[hf]);all_high.append(hdist);all_low.append(ldist)
        bad_high.extend(hs[np.any(hdist.reshape(-1,len(bary))>1.,axis=1)].tolist());bad_low.extend(ls[ldist>1.].tolist())
        regions.append(dict(material=int(key[0]),sourcePart=int(key[1]),component=int(key[2]),highToReducedMm=stats(hdist),reducedToHighMm=stats(ldist)))
    return dict(highToReducedMm=stats(np.concatenate(all_high)),reducedToHighMm=stats(np.concatenate(all_low)),highFacesAboveOneMm=bad_high,reducedFacesAboveOneMm=bad_low,regions=regions,sampling='Four deterministic interior samples on up to 6000 distributed high faces, plus up to 6000 reduced face centres; every material/part/connected-sheet domain included. Exact nearest-triangle distances within each domain; sampled rather than an exhaustive Hausdorff bound.')

def require_reduction_quality(audit,reduction):
    """An exhausted refinement budget must not silently publish an unchecked fit."""
    error=max(audit['highToReducedMm']['maximum'],audit['reducedToHighMm']['maximum'])
    if error>1. or reduction['novelOrientationFlagFaces']:
        raise ValueError('Reduction quality did not converge: '+str(dict(maximumSampledErrorMm=error,novelOrientationFlags=len(reduction['novelOrientationFlagFaces']))))


def refinement_locks(high,mesh,reduced,audit,reduction,previous=()):
    """Keep a local dense ring at actual error/novel-orientation locations."""
    from compare_af_bases import closest_surface
    high_faces=list(audit['highFacesAboveOneMm']);low_faces=np.unique(np.r_[audit['reducedFacesAboveOneMm'],reduction['novelOrientationFlagFaces']]).astype(int)
    material=high['sourceMaterial'][high['sourceFace']];part=high['sourceMesh'][high['sourceFace']]
    for face in low_faces:
        candidates=np.flatnonzero((material==reduced['material'][face])&(part==reduced['sourcePart'][face]));point=reduced['position'][reduced['triangles'][face]].mean(0)
        _,hit,_=closest_surface(point[None],mesh['position'][mesh['triangles'][candidates]]);high_faces.append(int(candidates[hit[0]]))
    if not high_faces:return np.asarray(previous,int)
    seeds=np.unique(mesh['triangles'][np.unique(high_faces)]);ring=np.isin(mesh['triangles'],seeds).any(1)
    return np.union1d(previous,np.unique(mesh['triangles'][ring])).astype(int)
