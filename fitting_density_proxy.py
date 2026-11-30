"""Independent lower-density AF fitting references; original AF data stays exact."""
import argparse,json,subprocess,time
from pathlib import Path
import numpy as np
from reference_surface import areas,unit,write_obj
from clean_reference import normals
from garment_simplification import surface_distances,stats
from garment_analysis import digest


def build(source,output,fraction,error_mm=.5,geometry_only=True,update=False):
    out=Path(output)
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);start=time.perf_counter();source=Path(source);before=digest(source);af=np.load(source);p=af['position'];t=af['triangles'];group=af['group'];uv=af['uv'];weights=af['weights'];vn=normals(p,t)
    edges=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1);locked=np.zeros(len(p),bool)
    # Preserve actual region cut boundaries, including the waist interface.
    for g in np.unique(group):
        ee=np.sort(t[group==g][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1);unique,count=np.unique(ee,axis=0,return_counts=True);locked[np.unique(unique[count==1])]=True
    locked[abs(p[:,0])<.01]=True
    group_names,gids=np.unique(group,return_inverse=True)
    key=np.c_[t.ravel(),np.repeat(gids,3)] if geometry_only else np.c_[t.ravel(),np.repeat(gids,3),np.rint(uv.reshape(-1,2)*1e7).astype(np.int64)]
    _,first,inverse=np.unique(key,axis=0,return_index=True,return_inverse=True);vertex=t.ravel()[first];tri=inverse.reshape(-1,3)
    ww=weights.reshape(-1,weights.shape[-1])[first];np.testing.assert_allclose(ww[inverse].reshape(weights.shape),weights,atol=1e-7)
    if geometry_only:
        attr=vn[vertex];attrweights=[.05]*3
    else:
        _,vectors=np.linalg.eigh(ww.T@ww);metric=ww@vectors[:,-8:];attr=np.c_[vn[vertex],uv.reshape(-1,2)[first],metric];attrweights=[.5]*3+[1.]*2+[.1]*metric.shape[1]
    backend=out/'backend';backend.mkdir();p[vertex].astype('<f4').tofile(backend/'positions.f32');tri.astype('<u4').tofile(backend/'indices.u32');attr.astype('<f4').tofile(backend/'attributes.f32');locked[vertex].astype('u1').tofile(backend/'locks.u8')
    (backend/'input.json').write_text(json.dumps(dict(targetTriangles=round(len(t)*fraction),errorMm=error_mm,attributeWeights=attrweights),indent=2)+'\n')
    bridge='simplify_proxy.mjs' if update else 'simplify.mjs'
    if update and not geometry_only:raise ValueError('Movable proxies require full-reference correspondence, not interpolated proxy UVs')
    subprocess.run(['node',str(Path('tools/density-reduction')/bridge),str(backend.resolve())],check=True)
    raw=np.fromfile(backend/'indices-reduced.u32','<u4').astype(int).reshape(-1,3);kept,remap=np.unique(raw,return_inverse=True);nt=remap.reshape(-1,3);original=vertex[kept];corner=first[kept];ng=group_names[gids[corner//3][nt[:,0]]]
    if np.any(np.ptp(gids[first[raw]//3],axis=1)):raise ValueError('Proxy crossed body region boundary')
    pos=p[original].copy();face_map=None;bary_map=None;vertex_weights=ww[kept]
    if update:
        from compare_af_bases import closest_surface
        pos=np.fromfile(backend/'positions-updated.f32','<f4').reshape(-1,3)[kept].astype(float);pos[locked[original]]=p[original[locked[original]]]
        face_map=np.full(len(pos),-1,int);bary_map=np.zeros((len(pos),3));vertex_group=gids[corner//3]
        for g in range(len(group_names)):
            ids=np.flatnonzero(vertex_group==g);faces=np.flatnonzero(gids==g);_,hit,bc=closest_surface(pos[ids],p[t[faces]])
            face_map[ids]=faces[hit];bary_map[ids]=bc
        # Every proxy sample is on the full AF reference. Seams/centre line keep
        # exact source positions; the mapping records the original triangle.
        pos=np.einsum('nc,ncj->nj',bary_map,p[t[face_map]]);pos[locked[original]]=p[original[locked[original]]]
        vertex_weights=np.einsum('nc,ncb->nb',bary_map,weights[face_map])
    geom,canonical=np.unique(original,return_inverse=True);first_geom=np.full(len(geom),len(original),int);np.minimum.at(first_geom,canonical,np.arange(len(original)));nn=normals(pos[first_geom],canonical[nt])[canonical[nt]]
    proxy=dict(position=pos,triangles=nt,normal=nn,uv=uv.reshape(-1,2)[corner][nt],weights=vertex_weights[nt],boneNames=af['boneNames'],group=ng,sourceAFVertex=original,sourceAFCorner=corner,sourceAFHash=np.array(before),method=np.array('Density reference only. Full AF body correspondence and movement targets remain on the original reference.'))
    if update:
        proxy['sourceAFSeedVertex']=proxy.pop('sourceAFVertex');proxy['sourceAFSeedCorner']=proxy.pop('sourceAFCorner');proxy['sourceAFFace']=face_map;proxy['sourceAFBarycentric']=bary_map
    if geometry_only:
        # Proxy UV interpolation is deliberately NOT substituted for the full
        # AF layout. Retained vertices/corners address the authoritative source.
        proxy.pop('uv');proxy['method']=np.array('Geometry/density proxy. UVs and motion must be evaluated on the full AF reference using the saved source identities.')
        with (out/'Fitting-density-proxy.obj').open('w') as f:
            f.write('# Geometry-only fitting proxy in millimetres; no replacement UV layout\n')
            for row in proxy['position']:f.write('v %.9f %.9f %.9f\n'%tuple(row))
            for n in nn.reshape(-1,3):f.write('vn %.9f %.9f %.9f\n'%tuple(n))
            for i,(tri,label) in enumerate(zip(nt,ng)):
                f.write('g '+str(label)+'\n');f.write('f '+' '.join(str(v+1)+'//'+str(3*i+j+1) for j,v in enumerate(tri))+'\n')
    else:write_obj(out/'Fitting-density-proxy.obj',proxy['position'],nt,nn,proxy['uv'],ng)
    np.savez_compressed(out/'fitting-density-reference.npz',**proxy)
    # Deterministic distributed samples in both directions; no exhaustive bound.
    report=dict(sourceHash=before,fractionRequested=fraction,selectionPolicy='Whole fitting surface; geometric error, region cut boundaries and centre line',geometryOnly=geometry_only,vertexPlacementUpdated=update,errorBudgetMm=error_mm,originalTriangles=len(t),proxyTriangles=len(nt),regions={},lockedVertices=int(locked.sum()),maximumProxyVertexMovementMm=float(np.linalg.norm(pos-p[original],axis=1).max()),lockedPositionMaximumErrorMm=float(np.linalg.norm(pos[locked[original]]-p[original[locked[original]]],axis=1).max(initial=0)),retainedUvError=None if geometry_only else 0.,nativeAFDataModified=False)
    for g in np.unique(group):
        full=p[t[group==g]];low=proxy['position'][nt[ng==g]];hs=np.unique(np.linspace(0,len(full)-1,min(6000,len(full)),dtype=int));ls=np.unique(np.linspace(0,len(low)-1,min(6000,len(low)),dtype=int));bary=np.array([[1/3]*3,[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]])
        high_dist=surface_distances(np.einsum('ci,fij->fcj',bary,full[hs]).reshape(-1,3),low);low_dist=surface_distances(np.einsum('ci,fij->fcj',bary,low[ls]).reshape(-1,3),full)
        report['regions'][str(g)]=dict(originalTriangles=len(full),proxyTriangles=len(low),densityFactor=len(low)/len(full)*areas(full).sum()/areas(low).sum(),originalMeanTriangleAreaMm2=float(areas(full).mean()),proxyMeanTriangleAreaMm2=float(areas(low).mean()),highToProxyMm=stats(high_dist),proxyToHighMm=stats(low_dist))
    report['sampledShapePassed']=all(max(r['highToProxyMm']['maximum'],r['proxyToHighMm']['maximum'])<=.5 for r in report['regions'].values());report['backend']=json.loads((backend/'backend-report.json').read_text());report['seconds']=time.perf_counter()-start
    assert before==digest(source);(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',default='outputs/af-rear-cleft-v3/af-fitting-reference.npz');p.add_argument('--output',required=True);p.add_argument('--fraction',type=float,required=True);p.add_argument('--preserve-attributes',action='store_true');p.add_argument('--update',action='store_true');p.add_argument('--error-mm',type=float,default=.5);a=p.parse_args();build(a.source,a.output,a.fraction,a.error_mm,not a.preserve_attributes,a.update)
