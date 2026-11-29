"""Inventory staged Bibo models, then inspect lossless MDL snapshots for UV sets."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from reference_surface import field


ROOT=Path('../.work/body-references/staged/Bibo+')
OUT=Path('outputs/bibo-nude-uv-inspection')


def prepare():
    OUT.mkdir(exist_ok=True);references={}
    for path in ROOT.glob('group_*.json'):
        group=json.loads(path.read_text())
        for option in group.get('Options',[]):
            for game,relative in option.get('Files',{}).items():
                if relative.lower().endswith('.mdl'):
                    full=(ROOT/relative.replace('\\','/')).resolve()
                    references.setdefault(str(full),[]).append(dict(group=group['Name'],option=option['Name'],gamePath=game))
    records=[];unique={}
    for path in sorted(ROOT.rglob('*.mdl')):
        digest=hashlib.sha256(path.read_bytes()).hexdigest();identifier=unique.setdefault(digest,'model-'+digest[:16])
        records.append(dict(id=identifier,path=str(path.resolve()),sha256=digest,bytes=path.stat().st_size,references=references.get(str(path.resolve()),[])))
    manifest=[dict(id=i,path=next(r['path'] for r in records if r['id']==i)) for i in unique.values()]
    (OUT/'inventory.json').write_text(json.dumps(records,indent=2)+'\n');(OUT/'decode-inputs.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(modelFiles=len(records),uniqueModelHashes=len(manifest))))


def inspect():
    records=json.loads((OUT/'inventory.json').read_text());summaries=[];arrays={};geometry={}
    for identifier in sorted({r['id'] for r in records}):
        s=json.loads((OUT/'decoded'/(identifier+'.json')).read_text());raw=Path(s['sourcePath']).read_bytes();assert hashlib.sha256(raw).hexdigest()==s['sha256']
        meshes=[]
        for lod in s['levels']:
            for m in lod['meshes']:
                if m['vertexCount']==0:
                    meshes.append(dict(lod=lod['id'],mesh=m['id'],material=m['material'],vertices=0,triangles=m['indexCount']//3,uvFields=[]))
                    continue
                uv_fields=[f for f in m['fields'] if f['usage']==4];sets=[]
                for f in uv_fields:
                    dtype,count={1:('<f4',2),2:('<f4',3),3:('<f4',4),13:('<f2',2),14:('<f2',4)}[f['type']]
                    a=np.ndarray((m['vertexCount'],count),dtype,raw,f['offset'],strides=(f['stride'],np.dtype(dtype).itemsize)).astype(float)
                    t=np.frombuffer(raw,'<u2',m['indexCount'],m['indexOffset']).reshape(-1,3)
                    pairs=[]
                    for k in range(count//2):
                        q=a[:,2*k:2*k+2];tu=q[t];area=(tu[:,1,0]-tu[:,0,0])*(tu[:,2,1]-tu[:,0,1])-(tu[:,1,1]-tu[:,0,1])*(tu[:,2,0]-tu[:,0,0])
                        used=np.unique(t);used_q=q[used]
                        pairs.append(dict(pair=k,minimum=q.min(0).tolist(),maximum=q.max(0).tolist(),zero=bool(np.all(q==0)),uniqueUsedCoordinates=len(np.unique(used_q,axis=0)),degenerateUvTriangles=int((abs(area)<1e-12).sum()),nondegenerateUvTriangles=int((abs(area)>=1e-12).sum())))
                        if lod['id']==0:arrays[identifier,m['id'],f['usageIndex'],k]=q[t]
                    stats=dict(usageIndex=f['usageIndex'],storageType=f['type'],components=count,pairs=pairs)
                    if count>=4:
                        stats['secondPairEqualsFirst']=bool(np.array_equal(a[:,:2],a[:,2:4]));stats['secondPairZero']=bool(np.all(a[:,2:4]==0))
                    sets.append(stats)
                entry=dict(lod=lod['id'],mesh=m['id'],material=m['material'],vertices=m['vertexCount'],triangles=m['indexCount']//3,uvFields=sets);meshes.append(entry)
                if lod['id']==0 and uv_fields:
                    t=np.frombuffer(raw,'<u2',m['indexCount'],m['indexOffset']).reshape(-1,3);p=field(raw,m,0)[t,:3]
                    key=hashlib.sha256(np.round(p,6).astype('<f8').tobytes()).hexdigest();geometry.setdefault(key,[]).append((identifier,m['id'],m['material']))
        summaries.append(dict(id=identifier,sha256=s['sha256'],sources=[r for r in records if r['id']==identifier],meshes=meshes))
    matches=[];different_uv=[]
    for entries in geometry.values():
        if len(entries)<2:continue
        materials={e[2] for e in entries}
        variants=[]
        for identifier,mid,material in entries:
            uv=arrays.get((identifier,mid,0,0));variants.append(dict(id=identifier,mesh=mid,material=material,uvSha256=hashlib.sha256(uv.astype('<f8').tobytes()).hexdigest() if uv is not None else None))
        if len(materials)>1:matches.append(variants)
        if len({r['uvSha256'] for r in variants})>1:different_uv.append(variants)
    report=dict(package=json.loads((ROOT/'meta.json').read_text())['Version'],modelFiles=len(records),uniqueModels=len(summaries),models=summaries,matchingOrderedGeometryDifferentMaterials=matches,matchingOrderedGeometryDifferentPrimaryUv=different_uv,sourceModelsUnchanged=True)
    (OUT/'uv-channel-report.json').write_text(json.dumps(report,indent=2)+'\n')
    materials=sorted({m['material'] for s in summaries for m in s['meshes']});print(json.dumps(dict(modelFiles=len(records),uniqueModels=len(summaries),materials=materials,matchingGeometryDifferentMaterials=len(matches),matchingGeometryDifferentPrimaryUv=len(different_uv)),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','inspect']);a=p.parse_args();prepare() if a.stage=='prepare' else inspect()
