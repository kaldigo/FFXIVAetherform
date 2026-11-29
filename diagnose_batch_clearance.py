"""Read-only linear feasibility probes for failed current layer constraints."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.optimize import linprog
from reconstruction_layers import witnesses,gaps,fixed_join_clearance
from reconstruct_gear_normals import GearNormalField
from reference_surface import areas,unit,boundary_edges


def run(folder):
    folder=Path(folder);root=folder/'run';a=json.loads((root/'analysis.json').read_text());s=np.load(root/'reconstruction/normal-map-reference.npz');cfg=json.loads((folder/'config.json').read_text());baseline=np.load(root/'reconstruction/control.npz')['position'];flat=np.load(root/'prepared/control.npz')['position'];t=s['triangles'];skin=np.zeros(len(t),bool);skin[a['skinFace']]=1;w=witnesses(flat,t,skin,8.);field=GearNormalField(s,cfg['snapshot'],cfg['assets']);authored=field.sample(np.repeat(s['sourceFace'],3),s['sourceBarycentric'].reshape(-1,3),False).reshape(-1,3,3);direction=np.zeros_like(baseline)
    for k in range(3):np.add.at(direction,t[:,k],authored[:,k]*areas(baseline[t])[:,None])
    direction=unit(direction);edges=np.asarray(boundary_edges(t),int);outline=np.unique(edges[:,:2]);masks={}
    for name,ids in [('current-hard-controls',a['reconstructionHardVertices']),('released-native-old-join-policy',a['reconstructionFixedNativeVertices']),('previous-all-native-old-join-policy',a['nativeVertices'])]:
        mask=np.zeros(len(baseline),bool);mask[ids]=1;mask[outline]=1;masks[name]=mask
    from garment_topology import weld_garment
    _,native_t=weld_garment(s);uv_edges={tuple(e) for e in a.get('uvSeamNativeEdges',[])};uv_vertices=set();parent=s['sourceFace'];source_bary=s['sourceBarycentric']
    for face in range(len(t)):
        for corner in range(3):
            for zero in np.flatnonzero(abs(source_bary[face,corner])<1e-12):
                edge=tuple(sorted(map(int,native_t[parent[face],[(zero+1)%3,(zero+2)%3]])))
                if edge in uv_edges:uv_vertices.add(int(t[face,corner]))
    material=np.unique(np.asarray(a['materialBoundaryEdges'],int))
    for name,added in [('native-outline-plus-material-joins',material),('native-outline-plus-uv-seams',sorted(uv_vertices))]:
        fixed=masks['released-native-old-join-policy'].copy();fixed[np.asarray(added,int)]=1;masks[name]=fixed
    report=dict(scope='Feasibility only: unrestricted scalar normal-direction corrections; no orientation/shape acceptance and no replacement mesh produced.',policies={})
    for name,fixed in masks.items():
        ww,join=fixed_join_clearance(w,baseline,t,fixed) if name not in ('released-native-old-join-policy','previous-all-native-old-join-policy') else (w,{})
        vertex=np.c_[t[ww['clothFace']],t[ww['skinFace']]];bary=np.c_[ww['clothBary'],-ww['skinBary']];values=bary*np.einsum('nkj,nj->nk',direction[vertex],ww['normal']);C=coo_matrix((values.ravel(),(np.repeat(np.arange(len(values)),6),vertex.ravel())),shape=(len(values),len(baseline))).tocsr()[:,~fixed];C.eliminate_zeros();deficit=ww['sourceGapMm']-gaps(baseline,t,ww);tick=time.perf_counter();fit=linprog(np.zeros(C.shape[1]),A_ub=-C,b_ub=-deficit,bounds=(None,None),method='highs',options={'time_limit':45.});report['policies'][name]=dict(status=int(fit.status),success=bool(fit.success),message=fit.message,seconds=time.perf_counter()-tick,fixedVertices=int(fixed.sum()),witnesses=len(deficit),fixedJoinCompatibility=join);print(name,report['policies'][name],flush=True)
    (folder/'clearance-feasibility.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder');a=p.parse_args();run(a.folder)
