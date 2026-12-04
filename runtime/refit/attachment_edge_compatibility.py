"""Locally refine incompatible mapped attachment edges, preserving native pins."""
import json,time
from pathlib import Path
import numpy as np


def incompatible_edges(mesh,binding,skin,inherited=()):
    from zone_skin_clearance import skin_pairs
    from zone_contact_geometry import barycentric
    p,t=mesh['position'],mesh['triangles'];native=mesh['sourceFace']
    q=binding['effectiveTargetAnchor']+np.einsum('nij,nj->ni',binding['bodyRotation'],binding['offsetSourcePosition']-binding['sourceAnchor'])
    fixed=binding['uvBackedVertex'].copy();fixed[np.unique(t[skin])]=True
    selected=set();records=[]
    for child,host in skin_pairs(q,t,skin):
        if tuple(sorted(map(int,native[[child,host]]))) in inherited:continue
        corners=np.flatnonzero(fixed[t[child]])
        if len(corners)<2:continue
        h=q[t[host]];n=np.cross(h[1]-h[0],h[2]-h[0]);size=np.linalg.norm(n)
        if size<1e-10:continue
        n/=size
        for a in range(len(corners)):
            for b in range(a+1,len(corners)):
                edge=t[child,corners[[a,b]]];segment=q[edge];distance=(segment-h[0])@n
                if distance.prod()>=0 or np.min(abs(distance))<1e-6:continue
                alpha=distance[0]/(distance[0]-distance[1]);point=segment[0]+alpha*(segment[1]-segment[0]);hb=barycentric(point,h)
                if hb.min()<=1e-8:continue
                selected.add(tuple(sorted(map(int,edge))))
                for u,v in t[host,[[0,1],[1,2],[2,0]]]:selected.add(tuple(sorted((int(u),int(v)))))
                records.append(dict(faces=[int(child),int(host)],edge=edge.tolist(),hostBarycentric=hb.tolist(),distanceMm=distance.tolist()))
    return selected,records,q


def split(mesh,selected,canonical=None):
    from normal_tessellation import split_cells
    from source_normal_domains import corner_normals
    p,t=mesh['position'],mesh['triangles'];count=len(p)
    edges=np.sort(t[:,[[0,1],[1,2],[2,0]]],axis=2)
    if canonical is not None:
        from dense_physical_sheet_points import groups
        reps=np.arange(count)
        for group in groups(mesh,canonical):reps[group]=group[0]
        physical={tuple(sorted(map(int,reps[list(edge)]))) for edge in selected}
        selected={tuple(map(int,edge)) for edge in edges.reshape(-1,2) if tuple(sorted(map(int,reps[edge]))) in physical}
    chosen=np.array(sorted(selected),int).reshape(-1,2)
    keys=chosen[:,0].astype(np.int64)*count+chosen[:,1];allkeys=edges[:,:,0].astype(np.int64)*count+edges[:,:,1]
    index=np.searchsorted(keys,allkeys);marked=(index<len(keys))&(keys[np.minimum(index,len(keys)-1)]==allkeys);mid=count+index;mid[~marked]=0
    v=np.r_[p,p[chosen].mean(1)];nt,local,oldface=split_cells(v,t,np.repeat(np.eye(3)[None],len(t),axis=0),np.arange(len(t)),mid,marked)
    result={}
    for key,array in mesh.items():
        if key.startswith('source') and key not in ('sourceFace','sourceBarycentric'):result[key]=array;continue
        if key in ('triangles','normal','sourceBarycentric'):continue
        if array.ndim>=2 and array.shape[:2]==(len(t),3):result[key]=np.einsum('fci,fi...->fc...',local,array[oldface])
        elif array.ndim and len(array)==len(t):result[key]=array[oldface]
        elif array.ndim==2 and array.shape==(count,3):result[key]=np.r_[array,array[chosen].mean(1)]
        else:result[key]=array
    result.update(position=v,triangles=nt,sourceFace=mesh['sourceFace'][oldface],sourceBarycentric=np.einsum('fci,fij->fcj',local,mesh['sourceBarycentric'][oldface]))
    result['normal']=corner_normals(result)
    if not np.array_equal(result['position'][:count],p):raise ValueError('Attachment refinement moved existing source vertices')
    return result


def retain_endpoints(binding,baseline):
    count=len(baseline['uvBackedVertex']);ids=np.flatnonzero(baseline['uvBackedVertex'])
    result=dict(binding)
    for key in ('sourceAnchor','targetAnchor','effectiveTargetAnchor','bodyRotation','uvBackedVertex','sourceFace','sourceBary','bodyFace','bodyBary','offsetSourcePosition','sourceBodyNormal','targetBodyNormal','canonicalBodyCutVertex','skinInterfaceBlend'):
        if key not in baseline or key not in result:continue
        value=result[key].copy();value[ids]=baseline[key][ids];result[key]=value
    return result


def repair(mesh,zones,face_zone,atlas,canonical=None,maximum_rounds=8,lineage_path=None,baseline_out=None):
    from zone_binding import bind
    from native_contact_history import original_contacts
    original_count=len(mesh['position']);history=original_contacts(mesh);events=[];start=time.perf_counter();native_pins=None;baseline=None
    for iteration in range(maximum_rounds+1):
        skin=np.array([zones[z].get('effectiveModel',zones[z]['model'])=='skin' for z in face_zone])
        if lineage_path is None:raise ValueError('Attachment refinement requires an explicit diagnostic lineage path')
        import hashlib
        np.savez(lineage_path,**{k:mesh[k] for k in ('triangles','sourceFace','sourceBarycentric')})
        analysis=dict(skinFace=np.flatnonzero(skin).tolist(),bodyRelativeFace=np.flatnonzero([zones[z].get('effectiveModel',zones[z]['model']) in ('body-relative','articulated-shell') for z in face_zone]).tolist(),inputHashes={str(lineage_path):hashlib.sha256(Path(lineage_path).read_bytes()).hexdigest()})
        binding,_=bind(mesh,analysis,atlas,'ffxiv-mirrored-skin')
        if baseline is None:
            baseline={k:v.copy() for k,v in binding.items() if isinstance(v,np.ndarray) and v.ndim and len(v)==original_count}
            if baseline_out is not None:baseline_out.update(baseline)
        else:binding=retain_endpoints(binding,baseline)
        selected,records,q=incompatible_edges(mesh,binding,skin,history)
        if native_pins is None:native_pins=(binding['uvBackedVertex'][:original_count].copy(),q[:original_count].copy())
        pinned,reference=native_pins
        if np.linalg.norm(q[:original_count][pinned]-reference[pinned],axis=1).max(initial=0)>1e-6:raise ValueError('Attachment refinement changed trusted existing endpoint addresses')
        events.append(dict(round=iteration,incompatibleEdgeCrossings=len(records),selectedEdges=len(selected),vertices=len(mesh['position']),triangles=len(mesh['triangles'])))
        if not selected:return mesh,face_zone,dict(accepted=True,events=events,addedVertices=len(mesh['position'])-original_count,seconds=time.perf_counter()-start,existingTrustedEndpointsMoved=False,originalNativeLineageRetained=True)
        if iteration==maximum_rounds:break
        old=mesh;mesh=split(mesh,selected,canonical)
        labels=np.full(len(old['sourcePosition']),-1,int);labels[old['sourceFace']]=face_zone;face_zone=labels[mesh['sourceFace']]
    return mesh,face_zone,dict(accepted=False,events=events,addedVertices=len(mesh['position'])-original_count,seconds=time.perf_counter()-start,reason='Attachment sampling did not converge; no unsafe mesh emitted')


def install(atlas_path,correspondence,output):
    import zone_refit,zone_binding
    from zone_constraints import compile_constraints
    from zone_surfaces import read_source
    original=zone_refit.prepare_source;dest=Path(output);dest.mkdir(parents=True,exist_ok=True);baseline={};original_bind=zone_binding.bind
    def bind(*args,**kwargs):
        binding,report=original_bind(*args,**kwargs)
        if baseline:binding=retain_endpoints(binding,baseline)
        return binding,report
    zone_binding.bind=bind;zone_refit.bind=bind
    def prepare(*args,**kwargs):
        result=original(*args,**kwargs);folder=Path(args[4]);mesh=dict(np.load(folder/'source.npz'));report=json.loads((folder/'zones.json').read_text());graph=zone_refit.load_graph(folder)
        canonical=np.load(correspondence)['canonicalNativeFace']
        after,_,audit=repair(mesh,report['zones'],graph['faceZone'],np.load(atlas_path),canonical,lineage_path=dest/'binding-lineage.npz',baseline_out=baseline)
        (dest/'audit.json').write_text(json.dumps(audit,indent=2))
        if not audit['accepted']:raise ValueError(audit['reason'])
        if not audit['addedVertices']:return result
        np.savez_compressed(dest/'endpoint-bindings.npz',**baseline)
        after,graph,lineage=compile_constraints(read_source(args[0]),report,after)
        np.savez_compressed(folder/'source.npz',**after);np.savez_compressed(folder/'reconstruction/normal-map-reference.npz',**after)
        np.savez_compressed(folder/'constraint-graph.npz',faceZone=graph['faceZone'],oldVertex=graph['oldVertex'],order=graph['order'])
        (folder/'graph.json').write_text(json.dumps(dict(roots={str(k):v.tolist() for k,v in graph['roots'].items()},order=graph['order'],lineage=lineage),indent=2))
        return result
    zone_refit.prepare_source=prepare
