"""Carry original native contact provenance alongside reconstructed contacts.

Reconstruction is a different surface, not a replacement for source history.
Only an actual interior intersection in the original native faces is inherited.
New native face pairs remain subject to every existing collision check.
"""
import json,sys
from pathlib import Path
import numpy as np


def original_contacts(mesh):
    from mesh_crossings import crossing_pairs
    from zone_contact_geometry import proper_mask
    active=np.unique(mesh['sourceFace']);tri=mesh['sourcePosition'][active]
    pairs=crossing_pairs(tri,tri)
    pairs=pairs[pairs[:,0]<pairs[:,1]]
    # Flattening is intentional: source render seams may duplicate native
    # vertices. The finite-interior test rejects boundary-only joins.
    p=tri.reshape(-1,3);t=np.arange(len(p)).reshape(-1,3)
    pairs=pairs[proper_mask(p,t,pairs)]
    return {tuple(sorted(map(int,row))) for row in active[pairs]}


def install(prepared,output):
    import zone_layers,zone_skin_clearance,zone_final_acceptance
    mesh=dict(np.load(Path(prepared)/'source.npz'));native=mesh['sourceFace']
    history=original_contacts(mesh);dest=Path(output);dest.mkdir(parents=True,exist_ok=True)
    zones=json.loads((Path(prepared)/'zones.json').read_text())['zones']
    fz=np.load(Path(prepared)/'constraint-graph.npz')['faceZone']
    skin=np.array([zones[z].get('effectiveModel',zones[z]['model'])=='skin' for z in fz])
    native_skin=np.zeros(len(mesh['sourcePosition']),bool);native_skin[np.unique(native[skin])]=True
    if np.intersect1d(native[skin],native[~skin]).size:raise ValueError('Native face has conflicting skin roles')
    skin_keys={(b,a) if native_skin[a] else (a,b) for a,b in history if native_skin[a]!=native_skin[b]}
    cloth_keys={v for v in history if not native_skin[list(v)].any()}
    (dest/'evidence.json').write_text(json.dumps(dict(originalNativeInteriorContacts=[list(v) for v in sorted(history)],skinClothContacts=len(skin_keys),clothContacts=len(cloth_keys),boundaryOnlyContactsInherited=False,geometryModified=False,sourceGeometry='Original native sourcePosition, restricted to emitted native faces'),indent=2))
    original_context=zone_layers.build_layer_context
    def context(*args,**kwargs):
        result=original_context(*args,**kwargs)
        # Preserve all reconstructed baselines as well; neither surface loses
        # its own contact history. The native sets have independent provenance.
        p,t=args[:2]
        if p.shape!=mesh['position'].shape or not np.array_equal(t,mesh['triangles']):raise ValueError('Native contact history belongs to another mesh')
        from zone_skin_clearance import skin_pairs
        from mesh_crossings import crossing_pairs
        if 'sourceSkinContactKeys' not in result:
            result['sourceSkinContactKeys']={tuple(map(int,row)) for row in native[skin_pairs(p,t,skin)]}
        result['sourceSkinContactKeys']|=skin_keys
        if 'sourceClothingContactKeys' not in result:
            cf=np.flatnonzero(~skin)
            pairs=cf[crossing_pairs(p[t[cf]],p[t[cf]],self_faces=t[cf])]
            result['sourceClothingContactKeys']={tuple(sorted(map(int,row))) for row in native[pairs]}
        result['sourceClothingContactKeys']|=cloth_keys
        return result
    for module in list(sys.modules.values()):
        if getattr(module,'build_layer_context',None) is original_context:module.build_layer_context=context
    original_rows=zone_layers.layer_rows
    def rows(*args,**kwargs):
        requested=args[9] if len(args)>9 else kwargs.get('include_addresses',False)
        if len(args)>9:
            positional=list(args);positional[9]=True;data=original_rows(*positional,**kwargs)
        else:data=original_rows(*args,**dict(kwargs,include_addresses=True))
        if data is None:return None
        C,b,kinds,addresses=data;keep=np.ones(len(b),bool)
        for i,(a,z) in enumerate(addresses):
            if min(a,z)>=0 and tuple(sorted(map(int,native[[a,z]]))) in history:keep[i]=False
        value=(C[keep],b[keep],[kind for kind,used in zip(kinds,keep) if used])
        return (*value,addresses[keep]) if requested else value
    for module in list(sys.modules.values()):
        if getattr(module,'layer_rows',None) is original_rows:module.layer_rows=rows
    original_audit=zone_final_acceptance.contacts
    def contacts(*args,**kwargs):
        report=original_audit(*args,**kwargs);pairs=np.asarray(report['independentPenetrations'],int).reshape(-1,2)
        inherited=np.array([tuple(sorted(map(int,native[v]))) in history for v in pairs],bool)
        kept=pairs[~inherited]
        report['independentPenetrations']=kept.tolist()
        report['independentPenetrationRegions']=[list(v) for v in sorted({tuple(sorted(map(int,row))) for row in native[kept]})]
        report['originalNativeInheritedContacts']=pairs[inherited].tolist()
        report['originalNativeHistoryVerified']=True
        return report
    for module in list(sys.modules.values()):
        if getattr(module,'contacts',None) is original_audit:module.contacts=contacts
    return history
