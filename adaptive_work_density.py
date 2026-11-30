"""Experimental adaptive sampling, separate from the frozen uniform-density study.

Normals guide sample spacing only. Reconstruction keeps its existing neutral
texture policy. Final geometry/fit error must be reviewed independently.
"""
import json
from pathlib import Path
import numpy as np
from reference_surface import load_snapshot,mesh_arrays,areas,unit
from garment_topology import weld_garment
from garment_analysis import incidence,digest,chains
from normal_tessellation import refine


def edge_limits(triangles,corner_normals,base_edge,factor,skin,feature,
                texture_curvature=None,shape_error_mm=.5,flat_span_mm=40.,rim_curvature=None):
    edge=triangles[:,[1,2,0]]-triangles[:,[0,1,2]];length=np.maximum(np.linalg.norm(edge,axis=2),1e-9)
    angle=np.arccos(np.clip(np.sum(corner_normals[:,[0,1,2]]*corner_normals[:,[1,2,0]],axis=2),-1,1));curvature=np.max(angle/length,axis=1)
    if texture_curvature is not None:curvature=np.maximum(curvature,.5*np.asarray(texture_curvature))
    if rim_curvature is not None:curvature=np.maximum(curvature,np.asarray(rim_curvature))
    # A chord-error sampling heuristic. It is not a certified final-fit bound.
    limit=np.minimum(flat_span_mm,np.sqrt(8*shape_error_mm/factor/np.maximum(curvature,1e-12)));limit=np.maximum(limit,1.)
    limit[skin|feature]=np.minimum(limit[skin|feature],base_edge)
    return limit,curvature


def boundary_curvatures(position,inc,face_count):
    boundary=[edge for edge,faces in inc.items() if len(faces)==1];vertex=np.zeros(len(position));result=np.zeros(face_count)
    for nodes,closed in chains(boundary):
        for k in (range(len(nodes)) if closed else range(1,len(nodes)-1)):
            a=position[nodes[k]]-position[nodes[k-1]];b=position[nodes[(k+1)%len(nodes)]]-position[nodes[k]];la=np.linalg.norm(a);lb=np.linalg.norm(b)
            if min(la,lb)<1e-9:continue
            angle=np.arccos(np.clip(a@b/la/lb,-1,1))
            # Sharp authored corners stay corners. Smooth outline turns need
            # samples even when the plate's surface normals are all identical.
            if angle<np.radians(60):vertex[nodes[k]]=max(vertex[nodes[k]],angle/(.5*(la+lb)))
    for edge in boundary:np.maximum.at(result,inc[edge],max(vertex[list(edge)]))
    return result


def texture_curvatures(source,snapshot,assets,triangles,inc):
    from reconstruct_gear_normals import GearNormalField
    field=GearNormalField(source,snapshot,assets);bary=[]
    for i in range(6):
        for j in range(6-i):bary.append([(i+1/3)/6,(j+1/3)/6,1-(i+j+2/3)/6])
    bary=np.array(bary);parents=np.repeat(np.arange(len(triangles)),len(bary));bc=np.tile(bary,(len(triangles),1));samples=field.sample(parents,bc).reshape(len(triangles),len(bary),3)
    avg=unit(samples.mean(1));center=triangles.mean(1);normal=unit(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]));links=[]
    for faces in inc.values():
        if len(faces)==2:
            a,b=faces
            if source['sourceMaterial'][a]==source['sourceMaterial'][b] and normal[a]@normal[b]>np.cos(np.radians(40)):links.append((a,b))
    if not links:return np.zeros(len(triangles))
    a,b=np.array(links).T;distance=np.linalg.norm(center[a]-center[b],axis=1);weight=np.exp(-.5*(distance/15.)**2)
    # Pool on the physical source-face graph, never across disconnected layers
    # or materials. This attenuates small shading texture rather than baking it.
    for _ in range(3):
        total=avg.copy();mass=np.ones(len(avg));np.add.at(total,a,avg[b]*weight[:,None]);np.add.at(total,b,avg[a]*weight[:,None]);np.add.at(mass,a,weight);np.add.at(mass,b,weight);avg=unit(total/mass[:,None])
    k=np.arccos(np.clip(np.sum(avg[a]*avg[b],axis=1),-1,1))/np.maximum(distance,1e-6);result=np.zeros(len(avg));np.maximum.at(result,a,k);np.maximum.at(result,b,k);return result


def prepare(snapshot,assets,density_reference,output,factor=4.,density_groups=None,density_control=None):
    out=Path(output)
    if out.exists():raise FileExistsError(out)
    if factor<=0 or not np.isfinite(factor):raise ValueError('Density factor must be positive and finite')
    s,raw,meshes=load_snapshot(snapshot);materials=json.loads((Path(assets)/'materials.json').read_text());paths=[x['path'] for x in materials];names=s['tables']['Bones'];fields={k:[] for k in ['sourcePosition','sourceNormal','sourceUv','sourceWeights','sourceGroups','sourceMesh','sourceMaterial']}
    for mesh in meshes:
        mid=next(i for i,path in enumerate(paths) if Path(path).name==mesh['material'].lstrip('/'));p,n,u,w=mesh_arrays(s,raw,mesh,names)
        for key,value in [('sourcePosition',p),('sourceNormal',n),('sourceUv',u),('sourceWeights',w),('sourceGroups',['material_'+str(mid)]*len(p)),('sourceMesh',[mesh['id']]*len(p)),('sourceMaterial',[mid]*len(p))]:fields[key].extend(value)
    source={k:np.array(v) for k,v in fields.items()};source.update(boneNames=np.array(names),sourceModelHash=np.array(s['sha256']));ref=np.load(density_reference);select=np.ones(len(ref['triangles']),bool) if density_groups is None else np.isin(ref['group'],density_groups)
    if not select.any():raise ValueError('No matching density reference region')
    mean=areas(ref['position'][ref['triangles'][select]]).mean();base=np.sqrt(mean/factor/.15)
    v,t=weld_garment(source);inc=incidence(t);feature=np.zeros(len(t),bool);material=source['sourceMaterial'];skin=np.array([materials[int(m)]['material']['ShaderPackage']['Name']=='skin.shpk' for m in material])
    for faces in inc.values():
        # Preserve skin/cloth attachment sampling. Straight free edges and
        # planar plate interiors need no blanket refinement; native corners
        # stay present, and their normal curvature controls curved-rim spacing.
        if len(faces)>2 or (skin[faces].any() and not skin[faces].all()):feature[faces]=True
    tc=texture_curvatures(source,snapshot,assets,v[t],inc);rc=boundary_curvatures(v,inc,len(t));limits,curvature=edge_limits(v[t],source['sourceNormal'],base,factor,skin,feature,tc,rim_curvature=rc);nv,nt,parent,bary=refine(v,t,limits)
    out.mkdir(parents=True);np.savez_compressed(out/'source-reference.npz',**source);np.savez_compressed(out/'control.npz',position=nv,triangles=nt,sourceFace=parent,sourceBarycentric=bary);np.savez_compressed(out/'adaptive-density.npz',nativeFaceMaxEdgeMm=limits,nativeFaceCurvature=curvature,nativeFaceTextureCurvature=tc,nativeFaceBoundaryCurvature=rc,skinFace=skin,featureFace=feature)
    report=dict(mode='experimental-spatial-normal-density-v1',factor=factor,vertices=len(nv),triangles=len(nt),afMeanTriangleAreaMm2=float(mean),uniformBaseEdgeMm=float(base),maxFlatSpanMm=40.,coarsenedNativeFaces=int(np.sum(limits>1.1*base)),skinFaces=int(skin.sum()),protectedFeatureFaces=int(feature.sum()),edgeMm=dict(minimum=float(limits.min()),median=float(np.median(limits)),maximum=float(limits.max())),densityReferenceGroups=density_groups,globalUniformDensityTargetEnforced=False,geometryAcceptance='Sampling heuristic; requires independent fitted-surface and contact review',inputHashes={str(p):digest(p) for p in [snapshot,Path(assets)/'materials.json',density_reference]})
    (out/'density-report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True);return report
