"""Check saved shape-preview invariants without certifying garment quality."""
import argparse,hashlib,json,zipfile
from pathlib import Path
import numpy as np
from garment_analysis import digest
from reference_surface import areas


def array_digest(path,key):
    result=hashlib.sha256()
    with zipfile.ZipFile(path) as archive,archive.open(key+'.npy') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):result.update(block)
    return result.hexdigest()


def audit(manifest_path):
    manifest_path=Path(manifest_path);rows=[]
    for case in json.loads(manifest_path.read_text())['cases']:
        root=Path(case['folder'])/'run';result=json.loads((Path(case['folder'])/'result.json').read_text())
        if result['status']!='shape-preview-complete':raise ValueError('Incomplete shape preview: '+case['model'])
        source=root/'reconstruction/normal-map-reference.npz';refit=root/'refit/mesh.npz';post=root/'postprocess/mesh.npz';s=np.load(source);r=np.load(refit);p=np.load(post);a=np.load(root/'refit/attachments.npz');d=np.load(root/'postprocess/postprocess.npz');analysis=json.loads((root/'analysis.json').read_text());ids=np.asarray(analysis['reconstructionProtectedVertices'],int);pin=d['protectedVertex'];uv=a['uvBackedVertex']
        invariant={key:array_digest(source,key)==array_digest(refit,key)==array_digest(post,key) for key in ['triangles','weights','boneNames','sourceFace','sourceBarycentric']}
        invariant['postprocessUvUnchanged']=array_digest(refit,'uv')==array_digest(post,'uv')
        cloth=np.ones(len(s['triangles']),bool);cloth[np.asarray(analysis['skinFace'],int)]=False
        invariant['clothUvUnchanged']=np.array_equal(s['uv'][cloth],r['uv'][cloth])
        source_error=float(np.linalg.norm(s['position'][ids]-s['authoredCurveBaseline'][ids],axis=1).max())
        uv_error=float(np.linalg.norm(r['position'][uv]-a['initialBodyRotationPosition'][uv],axis=1).max()) if uv.any() else 0.
        post_error=float(np.linalg.norm(p['position'][pin]-r['position'][pin],axis=1).max())
        invariant['reconstructionPinsExact']=source_error==0;invariant['uvRefitPositionsExact']=uv_error==0;invariant['postprocessProtectionsExact']=post_error==0
        geometry={}
        for label,g in [('reconstruction',s),('refit',r),('postprocess',p)]:
            v=g['position'];area=areas(v[g['triangles']]);geometry[label]=dict(finite=bool(np.isfinite(v).all()),minimumAreaMm2=float(area.min()),collapsedTriangles=int((area<1e-9).sum()))
            invariant[label+'Finite']=bool(np.isfinite(v).all())
        if not all(invariant.values()):raise ValueError('Invariant failure '+case['model']+': '+str(invariant))
        row=dict(model=case['model'],name=case['name'],vertices=len(p['position']),triangles=len(p['triangles']),fixedUvVertices=int(uv.sum()),profileVertices=len(ids),postprocessProtectedVertices=int(pin.sum()),invariants=invariant,geometry=geometry,reconstructionPinErrorMm=source_error,uvRefitErrorMm=uv_error,postprocessPinErrorMm=post_error,geometryAccepted=False,intersectionAudit='deferred for shape review',meshSha256=digest(post))
        rows.append(row);print(case['model'],'invariants verified',flush=True)
    report=dict(scope='Shape-preview preservation checks, not custom-fit acceptance',cases=rows)
    (manifest_path.parent/'preservation-audit.json').write_text(json.dumps(report,indent=2)+'\n');return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True);a=p.parse_args();audit(a.manifest)
