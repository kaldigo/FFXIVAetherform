"""Prepare native garment lineage and density without outfit or slot assumptions."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from reference_surface import load_snapshot,mesh_arrays,areas
from normal_tessellation import refine
from garment_analysis import digest
from garment_topology import weld_garment


def prepare(snapshot,assets,density_reference,output,factor=4.,density_groups=None,density_control=None,source_interfaces=None):
    output=Path(output)
    if output.exists():raise ValueError('Use a new preparation output directory')
    if factor<=0:raise ValueError('Density factor must be positive')
    s,raw,meshes=load_snapshot(snapshot);materials=json.loads((Path(assets)/'materials.json').read_text());bones=s['tables']['Bones']
    paths=[x['path'] for x in materials];fields={k:[] for k in ['sourcePosition','sourceNormal','sourceUv','sourceWeights','sourceGroups','sourceMesh','sourceMaterial']}
    for mesh in meshes:
        mid=next(i for i,path in enumerate(paths) if Path(path).name==mesh['material'].lstrip('/'))
        p,n,u,w=mesh_arrays(s,raw,mesh,bones)
        for key,value in [('sourcePosition',p),('sourceNormal',n),('sourceUv',u),('sourceWeights',w),('sourceGroups',['material_'+str(mid)]*len(p)),('sourceMesh',[mesh['id']]*len(p)),('sourceMaterial',[mid]*len(p))]:fields[key].extend(value)
    source={k:np.array(v) for k,v in fields.items()};source.update(boneNames=np.array(bones),sourceModelHash=np.array(s['sha256']))
    from native_lineage import face_domains
    source.update(face_domains(s,meshes))
    from array_archive import cache_arrays
    reference=cache_arrays(np.load(density_reference));select=np.ones(len(reference['triangles']),bool)
    if density_groups is not None:
        select=np.isin(reference['group'],density_groups)
        if not select.any():raise ValueError('No density reference faces match the requested groups')
    mean=areas(reference['position'][reference['triangles'][select]]).mean();surface=areas(source['sourcePosition']).sum();desired=surface/mean*factor
    interface_limit=float(np.sqrt(areas(reference['position'][reference['triangles']]).mean()/factor/.15))
    v,t=weld_garment(source);lo=np.sqrt(mean/factor);hi=6*lo;edge=np.sqrt(mean/factor/.15);best=None;cached=False
    active=np.flatnonzero(areas(v[t])>1e-10)
    inactive=np.setdiff1d(np.arange(len(t)),active)
    if np.any(source['sourceShapeFace'][inactive]>=0):raise ValueError('Zero-area native primitive participates in an alternate shape; cannot discard its lineage')
    if not len(active):raise ValueError('Source contains no positive-area garment primitives')
    def tessellate(edge):
        nv,nt,parent,bc=refine(v,t[active],edge,source_interfaces=source_interfaces,interface_max_edge=interface_limit)
        return nv,nt,active[parent],bc
    # Refinement retains every authored face and mandatory shared-cut split.
    # A denser incoming mesh cannot reach a lower count without simplification.
    requested=desired;floor=tessellate(float('inf'));minimum=len(floor[1]);desired=max(desired,minimum)
    if desired==minimum:
        nv,nt,parent,bc=floor;best=(0.,nv,nt,parent,bc,float(np.linalg.norm(nv[nt]-nv[nt[:,[1,2,0]]],axis=2).max()));cached=True
    if density_control is not None and not cached:
        previous=np.load(density_control);edges=previous['triangles'][:,[[0,1],[1,2],[2,0]]]
        edge=float(np.linalg.norm(previous['position'][edges[...,0]]-previous['position'][edges[...,1]],axis=-1).max())+1e-8
        nv,nt,parent,bc=tessellate(edge);error=abs(len(nt)/desired-1)
        if error<.03:best=(error,nv,nt,parent,bc,edge);cached=True
        print('Reused density calibration',len(nt),'relative error',error,flush=True)
    for iteration in range(0 if cached else 14):
        nv,nt,parent,bc=tessellate(edge);error=abs(len(nt)/desired-1)
        if best is None or error<best[0]:best=(error,nv,nt,parent,bc,edge)
        print('Density iteration',iteration+1,'triangles',len(nt),'target',round(desired),flush=True)
        if error<.015:break
        if len(nt)>desired:lo=edge
        else:hi=edge
        edge=(lo+hi)/2
    error,nv,nt,parent,bc,edge=best
    if error>.03:raise ValueError('Density calibration did not reach 3% tolerance')
    output.mkdir(parents=True);np.savez_compressed(output/'source-reference.npz',**source);np.savez_compressed(output/'control.npz',position=nv,triangles=nt,sourceFace=parent,sourceBarycentric=bc)
    report=dict(inputHashes={str(p):digest(p) for p in [snapshot,density_reference,Path(assets)/'materials.json']+([] if density_control is None else [density_control])},factor=factor,densityReferenceGroups=density_groups,vertices=len(nv),triangles=len(nt),relativeDensityError=error,maxEdgeMm=float(edge),afMeanTriangleAreaMm2=float(mean))
    report.update(requestedTriangles=float(requested),minimumLineageTriangles=int(minimum),effectiveTargetTriangles=float(desired),nativeDensityFloorApplied=bool(requested<minimum))
    report['nonRenderingNativeFacesExcluded']=np.setdiff1d(np.arange(len(t)),active).tolist()
    if source_interfaces is not None and len(source_interfaces):report.update(sharedInterfaceEdgeLimitMm=interface_limit,sharedSourceInterfaceEdges=len(source_interfaces),sharedSourceInterfaceHash=hashlib.sha256(np.asarray(source_interfaces,dtype='<f8').tobytes()).hexdigest())
    (output/'density-report.json').write_text(json.dumps(report,indent=2)+'\n');return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--snapshot',required=True);p.add_argument('--assets',required=True);p.add_argument('--density-reference',required=True);p.add_argument('--density-groups',nargs='+');p.add_argument('--output',required=True);p.add_argument('--factor',type=float,default=4.);a=p.parse_args()
    print(json.dumps(prepare(a.snapshot,a.assets,a.density_reference,a.output,a.factor,a.density_groups),indent=2))
