"""Lift analyzed hanging-panel support interfaces into reconstruction controls."""
import json
from pathlib import Path
import numpy as np


def construction_controls(source_path,control_path,policy_path,output):
    from transfer_support_analysis import transfer
    from garment_deformation import classify_with_policy,select_domain
    from garment_topology import weld_garment,native_vertex_ids
    from garment_analysis import digest
    out=Path(output);out.mkdir(parents=True,exist_ok=True);source=np.load(source_path);control=np.load(control_path)
    path=out/'construction-lineage.npz';np.savez_compressed(path,**{k:source[k] for k in ['sourcePosition','sourceMesh','sourceModelHash']},**{k:control[k] for k in ['sourceFace','sourceBarycentric']})
    policy=json.loads(Path(policy_path).read_text());data,replay=transfer(path,policy['compiled'],policy['denseSource'])
    if replay['unmappedFaces']:raise ValueError('Construction controls have unmapped source faces')
    _,supported=classify_with_policy(data['operations'],data['sourceRegion'],policy);domain=np.zeros(len(control['triangles']),bool)
    for spec in policy.get('supportDomains',[]):
        selected,_=select_domain(control['position'],control['triangles'],supported,data['sourceRegion'],spec);domain|=selected
    inside=np.unique(control['triangles'][domain]);outside=np.unique(control['triangles'][~domain]);fixed=np.union1d(np.intersect1d(inside,outside),np.asarray(policy.get('supportAnchorVertices',[]),int))
    v,t=weld_garment(source);native=native_vertex_ids(t,control,len(v));native_fixed=np.flatnonzero(np.isin(native,fixed))
    report=dict(policy=str(policy_path),policySha256=digest(policy_path),supportInterfaceVertices=len(fixed),nativeSupportVertices=len(native_fixed),domainFaces=int(domain.sum()),sourceReplay=replay)
    (out/'construction-controls.json').write_text(json.dumps(report,indent=2)+'\n');np.savez_compressed(out/'construction-controls.npz',fixedVertex=fixed,nativeAttachmentVertex=native_fixed,domainFace=domain,**data)
    return fixed,native_fixed,report
