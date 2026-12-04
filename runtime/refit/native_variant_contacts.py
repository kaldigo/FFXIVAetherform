"""Contact compatibility from native submesh attributes and game item states."""
import hashlib,json,struct,re
from pathlib import Path
import numpy as np
from native_visibility import variant_visible

def read_context(snapshot,states):
    path=Path(snapshot);s=json.loads(path.read_text());source=Path(s['sourcePath'])
    if not source.is_absolute():source=path.parent/source
    raw=source.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=s['sha256']:raise ValueError('Visibility source differs from native geometry')
    rows=s['tables']['SubMeshes'];count=len(rows)
    if all('AttributeMask' in row for row in rows):masks=np.asarray([r['AttributeMask'] for r in rows],np.uint32)
    elif count:
        needle=struct.pack('<II',rows[0]['IndexOffset'],rows[0]['IndexCount']);locations=[];at=0
        while True:
            at=raw.find(needle,at)
            if at<0:break
            if at+16*count<=len(raw) and all(struct.unpack_from('<II',raw,at+16*j)==(r['IndexOffset'],r['IndexCount']) for j,r in enumerate(rows)):locations.append(at)
            at+=1
        if len(locations)!=1:return np.ones((count,count),bool),dict(verified=False,reason='Native submesh attribute table not uniquely identified; every pair retained')
        masks=np.asarray([struct.unpack_from('<I',raw,locations[0]+16*j+8)[0] for j in range(count)],np.uint32)
    else:masks=np.zeros(0,np.uint32)
    if not states:
        has_variants=any(re.fullmatch(r'atr_[a-z]v_[a-j]',name) for name in s['tables']['Attributes'])
        return np.ones((count,count),bool),dict(verified=not has_variants,reason='No native variant attributes; every part conservatively co-visible' if not has_variants else 'No native item-state evidence supplied; every pair retained',states=[],submeshMasks=masks.tolist(),geometryDiscarded=False)
    visibility=np.asarray([variant_visible(s['tables']['Attributes'],masks,row['variantMask']) for row in states],np.uint32);coexist=visibility.T@visibility>0
    return coexist,dict(verified=True,sourceHash=s['sha256'],states=states,submeshMasks=masks.tolist(),nonCoVisibleSubmeshPairs=int(np.triu(~coexist,1).sum()),nonvariantAttributesAssumedVisible=True,geometryDiscarded=False)

def install(prepared,snapshot,states,output):
    import zone_final_acceptance,zone_layers,zone_skin_clearance,sys
    prepared=Path(prepared);mesh=dict(np.load(prepared/'source.npz'));coexist,evidence=read_context(snapshot,states);native_submesh=mesh['sourceSubmesh'];submesh=native_submesh[mesh['sourceFace']]
    if len(coexist) and submesh.max(initial=-1)>=len(coexist):raise ValueError('Visibility submesh address exceeds native table')
    destination=Path(output);destination.mkdir(exist_ok=True);(destination/'evidence.json').write_text(json.dumps(evidence,indent=2))
    def keep(pairs):
        pairs=np.asarray(pairs,int).reshape(-1,2);result=np.ones(len(pairs),bool);valid=(pairs>=0).all(1)
        if len(coexist):
            ids=np.flatnonzero(valid);known=(submesh[pairs[ids]]>=0).all(1);ids=ids[known]
            result[ids]=coexist[submesh[pairs[ids,0]],submesh[pairs[ids,1]]]
        return result
    zone_skin_clearance.native_variant_pair_mask=keep
    original_rows=zone_layers.layer_rows
    def layer_rows(*args,**kwargs):
        requested=args[9] if len(args)>9 else kwargs.get('include_addresses',False)
        if len(args)>9:
            positional=list(args);positional[9]=True;data=original_rows(*positional,**kwargs)
        else:data=original_rows(*args,**dict(kwargs,include_addresses=True))
        if data is None:return None
        C,b,kinds,addresses=data;valid=keep(addresses);result=(C[valid],b[valid],[kind for kind,live in zip(kinds,valid) if live])
        return (*result,addresses[valid]) if requested else result
    # Engine modules import this function both directly and through zone_layers.
    for module in list(sys.modules.values()):
        if getattr(module,'layer_rows',None) is original_rows:module.layer_rows=layer_rows
    original_contacts=zone_final_acceptance.contacts
    def contacts(*args,**kwargs):
        report=original_contacts(*args,**kwargs);pairs=np.asarray(report['independentPenetrations'],int).reshape(-1,2);valid=keep(pairs);excluded=pairs[~valid];kept=pairs[valid];parent=mesh['sourceFace']
        report['independentPenetrations']=kept.tolist();report['independentPenetrationRegions']=[list(v) for v in sorted({tuple(sorted(map(int,row))) for row in parent[kept]})]
        report['nonCoVisibleNativeVariantContacts']=excluded.tolist();report['nativeVariantVisibilityVerified']=evidence['verified'];report['allNativeGeometryRetained']=True
        return report
    original=zone_final_acceptance.contacts
    for module in list(sys.modules.values()):
        if getattr(module,'contacts',None) is original:module.contacts=contacts
    return evidence

def overlay(file):
    path=Path(file);source=path.read_text();source='native_variant_pair_mask=lambda pairs:np.ones(len(pairs),bool)\n'+source
    old='    return pair[~np.any(t[pair[:,0],:,None]==t[pair[:,1],None,:],axis=(1,2))]'
    new='    pair=pair[~np.any(t[pair[:,0],:,None]==t[pair[:,1],None,:],axis=(1,2))]\n    return pair[native_variant_pair_mask(pair)]'
    assert source.count(old)==1;source=source.replace(old,new)
    old="            cloth_cache.update(position=v,pairs=cf[query(v[t[cf]],v[t[cf]],self_faces=t[cf])])"
    new="            found=cf[query(v[t[cf]],v[t[cf]],self_faces=t[cf])]\n            cloth_cache.update(position=v,pairs=found[native_variant_pair_mask(found)])"
    assert source.count(old)==1;source=source.replace(old,new);path.write_text(source)
