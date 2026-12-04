"""Exact native-face/barycentric addresses for opposite render-copy samples."""
import itertools
import numpy as np

def groups(mesh,canonical):
    native=mesh['sourcePosition'];parent=mesh['sourceFace'];bary=mesh['sourceBarycentric'];t=mesh['triangles']
    permutations={}
    for f in np.flatnonzero(canonical!=np.arange(len(canonical))):
        a=canonical[f]
        order=min(itertools.permutations(range(3)),key=lambda o:np.linalg.norm(native[f]-native[a,np.asarray(o)],axis=1).max())
        permutations[int(f)]=np.asarray(order)
    table={};union=np.arange(len(mesh['position']))
    def root(a):
        while union[a]!=a:union[a]=union[union[a]];a=union[a]
        return int(a)
    for f,face in enumerate(parent):
        a=int(canonical[face]);order=permutations.get(int(face),np.arange(3));weights=np.empty((3,3));weights[:,order]=bary[f]
        for vertex,w in zip(t[f],weights):
            key=(a,*np.round(w,10));table.setdefault(key,[]).append((int(vertex),int(face)))
    for records in table.values():
        if len({f for v,f in records})<2:continue
        ids={v for v,f in records};first=min(ids)
        for v in ids:union[root(v)]=root(first)
    all_groups={}
    for v in range(len(union)):all_groups.setdefault(root(v),[]).append(v)
    return [np.asarray(g,int) for g in all_groups.values() if len(g)>1]

if __name__=='__main__':
    import os,sys,json
    from pathlib import Path
    case=Path(sys.argv[1]);mesh=dict(np.load(case/'output/geometry/source.npz'));canonical=np.load(case/'physical-sheet-analysis/correspondence.npz')['canonicalNativeFace'];g=groups(mesh,canonical)
    report=dict(groups=len(g),vertices=sum(map(len,g)),totalVertices=len(mesh['position']))
    for name,position in [('reconstructed',mesh['position'])]+([('latestFitted',np.load(case/'latest-contact-state.npz')['position'])] if (case/'latest-contact-state.npz').exists() else []):
        gaps=np.asarray([np.linalg.norm(position[x]-position[x[0]],axis=1).max() for x in g]);report[name]=dict(maximumGapMm=float(gaps.max(initial=0)),p95GapMm=float(np.percentile(gaps,95)) if len(gaps) else 0,groupsOver1Mm=int((gaps>1).sum()))
    (case/'dense-physical-sheet-diagnosis.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
