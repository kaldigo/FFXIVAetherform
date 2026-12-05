"""Register skin using its observed source body UV layout before AF mapping."""
import json,re
from functools import lru_cache
from pathlib import Path
import numpy as np
from mesh_corner_groups import corner_groups


@lru_cache(maxsize=1)
def domains():
    data=json.loads(Path(__file__).with_name('source-uv-domains.json').read_text())
    if data.get('schema')!=1 or data.get('canonicalRace')!=201:raise ValueError('Unsupported source body UV domain resource')
    return {key:{k:np.asarray(v,float) for k,v in row.items()} for key,row in data['domains'].items()}


def register(mesh,skin_faces,query,vertices,lookup,convention,resources=None):
    if convention!='ffxiv-mirrored-skin' or not len(query):return None
    resources=domains() if resources is None else resources
    materials=np.asarray(mesh.get('sourceMaterialName',mesh['sourceMaterial']))[mesh['sourceFace'][skin_faces]]
    keys=np.array([(m.group(1) if (m:=re.search(r'(c\d{4}b\d{4})_',str(name))) else '') for name in materials]).repeat(3)
    active=np.isin(keys,list(resources))
    if not active.any():return None
    points=np.zeros((len(query),3));valid=np.zeros(len(query),bool);records=[]
    for key in np.unique(keys[active]):
        row=resources[key];ids=np.flatnonzero(keys==key);f,b,ambiguous=lookup(row['uv'],query[ids],row['position'])
        ok=f>=0;selected=ids[ok];points[selected]=np.einsum('ni,nij->nj',b[ok],row['position'][f[ok]]);valid[selected]=True
        lengths=np.zeros(len(query));lengths[selected]=np.linalg.norm(row['position'][f[ok]]-row['position'][f[ok]][:,[1,2,0]],axis=2).max(1)
        maximum_spread=0.
        for vertex,hits in corner_groups(vertices,valid&(keys==key)):
            spread=float(np.linalg.norm(points[hits]-points[hits[0]],axis=1).max(initial=0));maximum_spread=max(maximum_spread,spread)
            # Half-precision chart aliases may differ slightly. A large
            # disagreement is not evidence for one physical body point.
            if spread>max(1e-3,.25*lengths[hits].max()):raise ValueError('Source body UV aliases disagree beyond their local surface: '+str(vertex))
            points[hits]=points[hits].mean(0)
        records.append(dict(bodyMaterial=key,corners=len(ids),registeredCorners=len(selected),missingCorners=int((~ok).sum()),ambiguousCorners=len(ambiguous),physicalAliasMaximumSourceSpreadMm=maximum_spread))
    return dict(active=active,valid=valid,points=points,report=records)
