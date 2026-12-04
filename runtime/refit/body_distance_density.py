"""Garment-independent, bounded body-distance density preparation prototype."""
import json,time
from pathlib import Path
import numpy as np
from reference_surface import areas
from garment_topology import weld_garment
from normal_tessellation import split_cells,interface_membership
from compare_af_bases import closest_surface

def spacing(distance,high,low,near,far):
    u=np.clip((distance-near)/(far-near),0,1);w=u*u*(3-2*u)
    return 1/np.sqrt((1-w)/high**2+w/low**2)

def refine_distance(v,t,body,high,low,skin,interfaces,interface_edge,near,far):
    parent=np.arange(len(t));bary=np.repeat(np.eye(3)[None],len(t),axis=0);distance=closest_surface(v,body)[0]
    protected=interfaces is not None and len(interfaces)>0;membership=interface_membership(v,interfaces) if protected else None
    for iteration in range(24):
        edges=np.sort(t[:,[[0,1],[1,2],[2,0]]],axis=-1);length=np.linalg.norm(v[edges[...,0]]-v[edges[...,1]],axis=2)
        limit=spacing(distance[edges].min(2),high,low[parent,None],near,far);limit[skin[parent]]=high
        if protected:limit[np.any((membership[edges[...,0]]&membership[edges[...,1]])!=0,axis=2)]=interface_edge
        count=len(v);keys=edges[...,0].astype(np.int64)*count+edges[...,1];selected_keys=np.unique(keys[length>limit*(1+1e-12)])
        if not len(selected_keys):return v,t,parent,bary,distance,iteration
        selected=np.c_[selected_keys//count,selected_keys%count];index=np.searchsorted(selected_keys,keys);marked=(index<len(selected_keys))&(selected_keys[np.minimum(index,len(selected_keys)-1)]==keys);mid=count+index;mid[~marked]=0
        points=(v[selected[:,0]]+v[selected[:,1]])*.5;v=np.r_[v,points];distance=np.r_[distance,closest_surface(points,body)[0]]
        if protected:membership=np.r_[membership,interface_membership(points,interfaces)]
        t,bary,parent=split_cells(v,t,bary,parent,mid,marked)
    raise ValueError('Body-distance density refinement exhausted')

def install(atlas_path,floor=8.,near=25.,far=100.):
    import zone_refit
    original=zone_refit.prepare
    def prepare(snapshot,assets,density_reference,output,factor=1.,density_groups=None,density_control=None,source_interfaces=None):
        if factor!=1. or floor<=0 or far<=near:raise ValueError('Invalid runtime density settings')
        start=time.perf_counter();output=Path(output);uniform=output.with_name(output.name+'-uniform-calibration')
        baseline=original(snapshot,assets,density_reference,uniform,factor,density_groups,source_interfaces=source_interfaces)
        source=dict(np.load(uniform/'source-reference.npz'));atlas=np.load(atlas_path);body=atlas['sourcePosition'][atlas['sourceTriangles']]
        material=json.loads((Path(assets)/'materials.json').read_text());skin=np.array([material[int(k)]['material']['ShaderPackage']['Name']=='skin.shpk' for k in source['sourceMaterial']])
        high=baseline['maxEdgeMm'];mean=baseline['afMeanTriangleAreaMm2'];native_area=areas(source['sourcePosition']);active=np.flatnonzero(native_area>1e-10);native_mean=float(native_area[active].mean())
        if not len(active):raise ValueError('No rendering source primitives')
        if np.any(source['sourceShapeFace'][np.setdiff1d(np.arange(len(native_area)),active)]>=0):raise ValueError('Zero-area alternate source primitive')
        v,t=weld_garment(source);original_points=v[t].copy();low=np.minimum(high*np.sqrt(max(1.,native_mean/(floor*mean))),high*np.sqrt(np.maximum(1.,native_area[active]/(floor*mean))))
        interface_edge=baseline.get('sharedInterfaceEdgeLimitMm',high)
        nv,nt,parent,bary,distance,rounds=refine_distance(v,t[active],body,high,low,skin[active],source_interfaces,interface_edge,near,far);parent=active[parent]
        expected=np.einsum('fci,fij->fcj',bary,original_points[parent]);error=float(np.linalg.norm(expected-nv[nt],axis=2).max(initial=0))
        before=original_points[parent];n0=np.cross(before[:,1]-before[:,0],before[:,2]-before[:,0]);n1=np.cross(nv[nt[:,1]]-nv[nt[:,0]],nv[nt[:,2]]-nv[nt[:,0]])
        if error>1e-6 or np.any(np.sum(n0*n1,axis=1)<=0) or not np.isfinite(nv).all():raise ValueError('Density refinement changed source lineage or orientation')
        output.mkdir();np.savez_compressed(output/'source-reference.npz',**source);np.savez_compressed(output/'control.npz',position=nv,triangles=nt,sourceFace=parent,sourceBarycentric=bary)
        report={**baseline,'mode':'body-distance-native-floor-v1','vertices':len(nv),'triangles':len(nt),'uniformTriangles':baseline['triangles'],'relativeDensityError':None,'uniformGlobalTargetEnforced':False,'densityFloorBasis':'Original native garment density, local and garment-average; not vanilla body','nativeFloorMultiplier':floor,'nearMm':near,'farMm':far,'highEdgeMm':high,'maximumFarEdgeMm':float(low.max()),'skinTriangles':int(skin[parent].sum()),'sourceLineageErrorMm':error,'refinementRounds':rounds,'seconds':time.perf_counter()-start}
        (output/'density-report.json').write_text(json.dumps(report,indent=2));print('BODY DISTANCE DENSITY',json.dumps({k:report[k] for k in ['triangles','uniformTriangles','skinTriangles','seconds']}),flush=True)
        return report
    zone_refit.prepare=prepare
