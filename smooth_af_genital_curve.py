"""A broad curve guide replaces pointwise genital coverage/contact features."""
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import spsolve
from review_af_fitting_genital import cut_segments
from tighten_af_genital import bending,overlay_samples,coverage_rows
from clean_reference import normals
from mesh_crossings import crossing_pairs
from reference_surface import write_obj
from transfer_landmarks import read_points


def broad_curve(s,height):
    """Fit one cubic to uniform longitudinal samples, with no local knots."""
    centre=(s.min()+s.max())/2;scale=np.ptp(s)/2
    coefficients=np.polynomial.polynomial.polyfit((s-centre)/scale,height,3)
    def evaluate(values):return np.polynomial.polynomial.polyval((np.asarray(values)-centre)/scale,coefficients)
    second=np.polynomial.polynomial.polyval(np.linspace(-1,1,301),np.polynomial.polynomial.polyder(coefficients,2))/scale**2
    if second.max()>=0:raise ValueError('Broad guide does not have one consistent curvature direction')
    return evaluate,dict(coefficients=coefficients.tolist(),centreSmm=float(centre),scaleSmm=float(scale),
        secondDerivativeRangePerMm=[float(second.min()),float(second.max())])


def run(args):
    source=Path('outputs/af-fitting-genital-v5');out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    source_hash=hashlib.sha256((source/'af-fitting-reference.npz').read_bytes()).hexdigest()
    d=dict(np.load(source/'af-fitting-reference.npz'));previous=d['position'];v=d['parentPosition'];t=d['triangles'];ids=d['genitalPatchVertex'];faces=d['genitalPatchFace'];frame=d['genitalChartFrame'];origin=d['genitalChartOrigin'];uv=d['genitalChart']
    remap=np.full(len(v),-1,int);remap[ids]=np.arange(len(ids));lt=remap[t[faces]];fixed=remap[d['genitalFixedVertex']]
    local=(previous[ids]-origin)@frame
    points=cut_segments(local[lt],0,.2).reshape(-1,3);points=points[np.argsort(points[:,1])]
    s=np.linspace(points[:,1].min(),points[:,1].max(),241);old_curve=np.interp(s,points[:,1],points[:,2]);curve,fit=broad_curve(s,old_curve)
    old_at_vertices=np.interp(uv[:,1],points[:,1],points[:,2]);x=uv[:,0]/10;z=(uv[:,1]-fit['centreSmm'])/fit['scaleSmm']
    transverse=np.column_stack((x,x*z,x*z*z,x*x,x*x*z,x*x*z*z))
    H,mass=bending(uv,lt);root=np.sqrt(mass)
    cross_coef=np.linalg.lstsq(transverse*root[:,None],(local[:,2]-old_at_vertices)*root,rcond=None)[0]
    guide=curve(uv[:,1])+transverse@cross_coef
    # Pin a broad centre band to the smooth guide, not to original feature
    # heights. The collar supplies the transition back into the retained body.
    centre_band=(abs(uv[:,0])<2)&(uv[:,1]>-22)&(uv[:,1]<50)
    centre_band[fixed]=False;constrained=np.unique(np.r_[fixed,np.flatnonzero(centre_band)]);free=np.setdiff1d(np.arange(len(ids)),constrained)
    residual=np.zeros(len(ids));residual[fixed]=local[fixed,2]-guide[fixed]
    residual[free]=spsolve(H[free][:,free],-(H[free][:,constrained]@residual[constrained]))
    height=guide+residual;q=previous.copy();movable=np.setdiff1d(np.arange(len(ids)),fixed)
    target=np.column_stack((uv,height));q[ids[movable]]=target[movable]@frame.T+origin
    np.testing.assert_array_equal(q[ids[fixed]],previous[ids[fixed]])
    changed=np.linalg.norm(q-v,axis=1)>1e-9
    np.testing.assert_array_equal(q[~d['genitalModifiedVertex']],previous[~d['genitalModifiedVertex']])
    pairs=crossing_pairs(q[t],q[t],self_faces=t);old_pairs=crossing_pairs(v[t],v[t],self_faces=t)
    if set(map(tuple,pairs))-set(map(tuple,old_pairs)) or changed[t].any(1)[pairs].any():raise ValueError('Smooth guide created a self-intersection')
    np.testing.assert_array_equal(q[v[:,1]>950],v[v[:,1]>950]);np.testing.assert_array_equal(q[v[:,1]<840],v[v[:,1]<840]);np.testing.assert_array_equal(q[v[:,2]<-14],v[v[:,2]<-14])
    original_local=(v[ids]-origin)@frame;overlay=overlay_samples(original_local,lt,uv);A,missing=coverage_rows(uv,lt,overlay[:,:2]);gap=np.asarray(A@height).ravel()-overlay[:,2]
    if len(missing):raise ValueError('Coverage audit missed source chart locations')
    output=dict(d);output.update(position=q,normal=normals(q,t)[t],previousGenitalPosition=previous,genitalModifiedVertex=changed,modifiedVertex=d['modifiedVertex']|changed)
    np.savez_compressed(out/'af-fitting-reference.npz',**output);write_obj(out/'AF-Fitting-Small-MediumB.obj',q,t,output['normal'],d['uv'],d['group'])
    shutil.copyfile(source/'AF-Fitting.points.json',out/'AF-Fitting.points.json');names,face,bary=read_points(out/'AF-Fitting.points.json')
    np.savez_compressed(out/'af-fitting-landmarks.npz',names=np.array(names),face=face,bary=bary,position=np.einsum('ni,nij->nj',bary,q[t[face]]),parentPosition=np.einsum('ni,nij->nj',bary,v[t[face]]),sourcePosition=np.einsum('ni,nij->nj',bary,d['sourcePosition'][t[face]]))
    shutil.copyfile(source/'genital-diagnostics.npz',out/'genital-diagnostics.npz');np.savez_compressed(out/'smooth-curve-guide.npz',s=s,previousHeight=old_curve,guideHeight=curve(s),guideAtVertices=guide,centreBand=centre_band,overlay=overlay,originalSkinGap=gap)
    actual=(q[ids]-origin)@frame;sections=cut_segments(actual[lt],0,.2).reshape(-1,3);sections=sections[np.argsort(sections[:,1])];review_s=np.linspace(-20,48,301)
    actual_profile=np.interp(review_s,sections[:,1],sections[:,2]);curve_error=actual_profile-curve(review_s)
    report=dict(method='Single broad cubic longitudinal guide plus smooth transverse polynomial and fixed-collar biharmonic transition. No pointwise skin-coverage or crest constraints in the fitting interior.',
        source=(source/'af-fitting-reference.npz').as_posix(),sourceSha256=source_hash,guide=fit,redAnnotationUsedAsCoordinates=False,
        guideBandVertices=int(centre_band.sum()),maximumChangeFromPreviousMm=float(np.linalg.norm(q-previous,axis=1).max()),
        centreProfileGuideErrorRmsMm=float(np.sqrt(np.mean(curve_error**2))),centreProfileGuideErrorMaxMm=float(abs(curve_error).max()),
        lowestEditedYmm=float(q[changed,1].min()),originalSkinClippingAllowed=True,maximumOriginalSkinClipDepthMm=float(np.maximum(-gap,0).max()),
        localSelfIntersections=0,remainingOriginalSeamContacts=len(pairs),removedOriginalGenitalIntersectionPairs=len(old_pairs)-len(pairs),
        topologyUVsWeightsAndPointAddressesUnchanged=True,acceptedBreastsButtAndThighsExact=True,
        scope='Broad genital fitting curve. Original hidden skin may intersect the fitting envelope; original anatomical crests no longer dictate interior curvature. Native topology and all previously protected regions retained.')
    (out/'af-broad-curve-report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
    assert hashlib.sha256((source/'af-fitting-reference.npz').read_bytes()).hexdigest()==source_hash
    if not args.no_manifest:
        path=Path('af-fitting-mesh.json');archive=Path('af-fitting-mesh-genital-v5.json')
        if not archive.exists():archive.write_bytes(path.read_bytes())
        manifest=json.loads(path.read_text());manifest.update(stage='Accepted breast v2 plus broad smooth genital curve',status='Lower-body revision prepared for review',report=(out/'af-broad-curve-report.json').as_posix())
        manifest['artifacts']={p.name:dict(path=p.as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [out/'af-fitting-reference.npz',out/'AF-Fitting-Small-MediumB.obj',out/'AF-Fitting.points.json',out/'af-fitting-landmarks.npz']}
        path.write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='outputs/af-fitting-genital-v6');p.add_argument('--no-manifest',action='store_true');run(p.parse_args())
