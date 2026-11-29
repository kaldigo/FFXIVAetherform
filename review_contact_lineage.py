"""Distinguish redistributed source contacts from new native contact regions."""
import argparse,json
from pathlib import Path
import numpy as np
from compare_af_bases import closest_surface
from reconstruct_normal_map import geometric


def summarize(parent,stage_pairs):
    native={key:set(map(tuple,parent[pairs].tolist())) for key,pairs in stage_pairs.items()}
    original_cloth={p[1] for p in native['original']};report={}
    for stage,previous in [('reconstruction','original'),('currentRefit','reconstruction')]:
        new=native[stage]-native[previous]
        new_cloth={p[1] for p in new}
        report[stage]=dict(nativeContactPairs=len(native[stage]),newNativeContactPairs=len(new),newNativeClothFaces=len(new_cloth),nativeClothFacesOutsideOriginalContacts=sorted(new_cloth-original_cloth),newNativePairs=sorted(new))
    return report


def run(root):
    root=Path(root);rows=[]
    for case in json.loads((root/'cases.json').read_text())['cases']:
        folder=Path(case['folder']);result=folder/'result.json'
        if not result.exists() or json.loads(result.read_text())['status']!='current-preview-complete':continue
        s=np.load(folder/'run/reconstruction/normal-map-reference.npz');pairs=np.load(folder/'run/failure-locations.npz')
        report=summarize(s['sourceFace'],{key:pairs[key+'Pairs'] for key in ['original','reconstruction','currentRefit']})
        source=s['sourcePosition'];records={}
        for stage,r in report.items():
            records[stage]=[dict(sourceFace=int(i),sourceMesh=int(s['sourceMesh'][i]),sourceMaterial=int(s['sourceMaterial'][i]),sourceCentroidMm=source[i].mean(0).tolist()) for i in r['nativeClothFacesOutsideOriginalContacts']]
        report['newRegionLocations']=records
        final=Path(json.loads(result.read_text())['finalMesh']);q=np.load(final)['position'];t=s['triangles'];analysis=json.loads((folder/'run/analysis.json').read_text());skin=np.asarray(analysis['skinFace'],int)
        new_faces=report['currentRefit']['nativeClothFacesOutsideOriginalContacts']
        if new_faces and len(skin):
            ids=np.flatnonzero(np.isin(s['sourceFace'],new_faces));bary=np.array([[1.,0,0],[0,1.,0],[0,0,1.],[.5,.5,0],[0,.5,.5],[.5,0,.5],[1/3]*3]);query=np.einsum('ci,fij->fcj',bary,q[t[ids]]).reshape(-1,3)
            distance,face,bc=closest_surface(query,q[t[skin]]);foot=np.einsum('ni,nij->nj',bc,q[t[skin[face]]]);gap=np.sum((query-foot)*geometric(q,t[skin])[face],axis=1);inside=bc.min(1)>1e-6
            report['newRefitRegionDepthSamples']=dict(samples=len(query),interiorFootSamples=int(inside.sum()),interiorSamplesBehindSkinOver01Mm=int((inside&(gap<-.1)).sum()),maximumInteriorSampleDepthMm=float(max(0,-gap[inside].min())) if inside.any() else 0.,note='Corners, edge midpoints and face centres on new native cloth contact regions. Only nearest points inside skin triangles contribute to signed depths; boundary-edge projections are excluded.')
        report['interpretation']='New refined pair IDs alone may only redistribute existing contacts. Native-face lineage removes that subdivision effect. Locations remain review flags; touching, coplanar contact and penetration are not distinguished by pair counts.'
        (folder/'run/contact-lineage-review.json').write_text(json.dumps(report,indent=2)+'\n')
        rows.append(dict(model=case['model'],name=case['name'],**report))
    (root/'contact-lineage-review.json').write_text(json.dumps(rows,indent=2)+'\n');return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root');a=p.parse_args();run(a.root)
