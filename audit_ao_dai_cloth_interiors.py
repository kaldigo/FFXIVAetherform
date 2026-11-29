"""Preservation and local pinching audit of the full released-interior Ao Dai run."""
import argparse,json
from pathlib import Path
import numpy as np
from garment_analysis import digest


def run(output):
    out=Path(output);root=out/'run';analysis=json.loads((root/'analysis.json').read_text());s=np.load(root/'reconstruction/normal-map-reference.npz');final=np.load(root/'deformation/mesh.npz');old=np.load('outputs/nine-outfit-current-v1/c0201e6043_top/run/reconstruction/normal-map-reference.npz');t=s['triangles'];baseline=s['authoredCurveBaseline'];p=s['position'];hard=np.array(analysis['reconstructionHardVertices'],int);released=np.array(analysis['reconstructionReleasedNativeVertices'],int);support=np.load(root/'construction-analysis/construction-controls.npz')['fixedVertex'];attachment=np.load(root/'refit/attachments.npz');uv=attachment['uvBackedVertex'].astype(bool);initial=np.load(root/'refit/mesh.npz')['position']
    report=dict(status='Full shape preview with released cloth interiors',releasedNativeClothVertices=len(released),hardReconstructionVertices=len(hard),supportInterfaceVertices=len(support),hardReconstructionMovementMaximumMm=float(np.linalg.norm(p[hard]-baseline[hard],axis=1).max()),supportReconstructionMovementMaximumMm=float(np.linalg.norm(p[support]-baseline[support],axis=1).max()),releasedNativeMovementMm=dict(median=float(np.median(np.linalg.norm(p[released]-baseline[released],axis=1))),maximum=float(np.linalg.norm(p[released]-baseline[released],axis=1).max())),uvAttachmentFinalDriftMaximumMm=float(np.linalg.norm(final['position'][uv]-initial[uv],axis=1).max()) if uv.any() else 0.,payloadUnchanged={k:np.array_equal(s[k],old[k]) for k in ['triangles','uv','weights','boneNames','sourceFace','sourceBarycentric']},finalClothingUvUnchanged=bool(np.array_equal(final['uv'][~np.isin(np.arange(len(t)),analysis['skinFace'])],old['uv'][~np.isin(np.arange(len(t)),analysis['skinFace'])])),sourcePinSites=[])
    front=np.cross(baseline[t[:,1]]-baseline[t[:,0]],baseline[t[:,2]]-baseline[t[:,0]])[:,2]>0;panel=np.load('outputs/ao-dai-dimple-diagnosis-v1/sites.npz')['selectedFace'];visible=np.unique(t[front&panel]);prior=json.loads(Path('outputs/ao-dai-dimple-control-probes-v1/front-sheet-ring-depths.json').read_text())['sites']
    for previous in prior:
        anchor=previous['anchorGlobalVertex'];radius=np.linalg.norm(baseline[visible,:2]-baseline[anchor,:2],axis=1);ring=visible[(radius>5)&(radius<20)];xy=p[ring,:2]-p[anchor,:2];x,y=xy.T;A=np.c_[np.ones(len(x)),x,y,x*x,x*y,y*y];fit=np.linalg.lstsq(A,p[ring,2],rcond=None)[0];report['sourcePinSites'].append(dict(circle=previous['circle'],vertex=anchor,released=anchor in released,previousSignedRecessMm=previous['stages']['current']['anchorRecessBelowRingFitMm'],newSignedRecessMm=float(fit[0]-p[anchor,2]),nativeMovementMm=float(np.linalg.norm(p[anchor]-baseline[anchor]))))
    report['finalPayloadUnchanged']={k:np.array_equal(final[k],old[k]) for k in ['triangles','weights','boneNames','sourceFace','sourceBarycentric']}
    manifest=json.loads((root/'run.json').read_text());report['preservedInputHashes']=manifest['inputHashes'];assert all(digest(f)==h for f,h in manifest['inputHashes'].items())
    report['postprocess']=json.loads((root/'postprocess/report.json').read_text())['protectedMovementMm'];report['drapeRouting']=json.loads((root/'deformation/report.json').read_text());report['layerSeparation']=json.loads((root/'reconstruction/layer-report.json').read_text());(out/'preservation-and-shape-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ['drapeRouting','layerSeparation','preservedInputHashes']},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);args=parser.parse_args();run(args.output)
