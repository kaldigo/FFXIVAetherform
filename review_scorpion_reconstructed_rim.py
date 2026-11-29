"""Compare and audit a normal-guided rim reconstructed inside the normal solve."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.interpolate import CubicHermiteSpline
from garment_analysis import digest
from reference_surface import unit,areas,boundary_edges
from clean_reference import normals
from reconstruct_gear_normals import GearNormalField
from compare_rebuilt_material_normals import rebuilt_frames,MaterialSampler
from diagnose_scorpion_reconstruction import BASE,load_stages,stats
from review_garment_batch import bounds_for
from surface_diagnostics import raster
from mesh_crossings import crossing_pairs
from audit_garment_batch import array_digest


def strict_crossing(a,b,tol=1e-7):
    result=np.zeros(len(a),bool)
    for first,other in [(a,b),(b,a)]:
        for i,j in [(0,1),(1,2),(2,0)]:
            start=first[:,i];direction=first[:,j]-start;e1=other[:,1]-other[:,0];e2=other[:,2]-other[:,0];h=np.cross(direction,e2);det=np.sum(e1*h,axis=1);valid=abs(det)>tol;inv=np.zeros(len(det));inv[valid]=1/det[valid];s=start-other[:,0];u=np.sum(s*h,axis=1)*inv;q=np.cross(s,e1);v=np.sum(direction*q,axis=1)*inv;where=np.sum(e2*q,axis=1)*inv
            result|=valid&(u>tol)&(v>tol)&(u+v<1-tol)&(where>tol)&(where<1-tol)
    return result


def local_crossings(position,t,changed):
    hits=crossing_pairs(position[t[changed]],position[t]);pairs=np.c_[changed[hits[:,0]],hits[:,1]]
    shared=np.any(t[pairs[:,0],:,None]==t[pairs[:,1],None,:],axis=(1,2));pairs=np.unique(np.sort(pairs[~shared],axis=1),axis=0)
    strict=pairs[strict_crossing(position[t[pairs[:,0]]],position[t[pairs[:,1]]])]
    return pairs,strict


def run(output):
    out=Path(output);s,p,_=load_stages(BASE);path=out/'reconstruction/normal-map-reference.npz';g=np.load(path);t=s['triangles'];old=p['separated'];new=g['position'];flat=p['linear'];reg=np.load('outputs/scorpion-reconstruction-stages-v1/source-analysis.npz')['sourceRegion'];line=np.load('outputs/scorpion-rim-diagnosis-v1/rim-lineage.npz');rim=line['refinedArcVertex'];anchors=line['sourceArcPosition'];e=np.diff(anchors,axis=0);length=np.linalg.norm(e,axis=1);knots=np.r_[0,np.cumsum(length)]
    u=np.sum((flat[rim,None]-anchors[None,:-1])*e[None],axis=2)/np.sum(e*e,axis=1);projection=anchors[None,:-1]+np.clip(u,0,1)[:,:,None]*e[None];owner=np.linalg.norm(flat[rim,None]-projection,axis=2).argmin(1);param=knots[owner]+np.clip(u[np.arange(len(rim)),owner],0,1)*length[owner];_,first,inv=np.unique(param.round(8),return_index=True,return_inverse=True);ordered=rim[first]
    boundary=json.loads((out/'reconstruction/boundary-reconstruction-report.json').read_text());curve=boundary['curves'][0];spline=CubicHermiteSpline(curve['knotsMm'],curve['anchorsMm'],curve['tangents']);curve_error=np.linalg.norm(new[rim]-spline(param),axis=1)
    movement=np.linalg.norm(new-old,axis=1);report=dict(status='Separate normal-guided reconstruction trial; not promoted to working mesh',maximumMovementMm=float(movement.max()),maximumRimMovementMm=float(movement[rim].max()),nativeVertexMovementMm=stats(movement[s['fixedNativeVertex']]),outsideSelectedShoulderMovementMm=stats(movement[np.unique(t[reg!=6])]),curveConditionReplayErrorMm=stats(curve_error),rim={})
    for label,q in [('previous',old),('normalGuidedReconstruction',new)]:
        vector=unit(np.diff(q[ordered][:,[2,1]],axis=0));turn=np.degrees(np.arccos(np.clip(np.sum(vector[:-1]*vector[1:],axis=1),-1,1)));paired=max(float(np.linalg.norm(q[rim[inv==k]]-q[rim[inv==k]][0],axis=1).max()) for k in np.unique(inv));report['rim'][label]=dict(sideViewSegmentTurnDegrees=stats(turn),maximumCoincidentSheetGapMm=paired)
    other_boundary=np.setdiff1d(np.unique(np.asarray(boundary_edges(t),int)[:,:2]),rim);report['otherBoundaryMovementMm']=stats(movement[other_boundary]);report['minimumAreaMm2']=float(areas(new[t]).min());report['payloadUnchanged']={key:array_digest(BASE/'reconstruction/normal-map-reference.npz',key)==array_digest(path,key) for key in ['triangles','uv','weights','boneNames','sourceFace','sourceBarycentric']}
    changed=np.flatnonzero((movement[t]>1e-6).any(1));crossings={};saved={}
    for label,q in [('previous',old),('normalGuidedReconstruction',new)]:
        pairs,strict=local_crossings(q,t,changed);crossings[label]=set(map(tuple,strict.tolist()));saved[label+'ContactPairs']=pairs;saved[label+'StrictCrossings']=strict;report[label+'IntersectionAudit']=dict(contactPairs=len(pairs),properTransverseCrossings=len(strict));print(label,report[label+'IntersectionAudit'],flush=True)
    introduced=sorted(crossings['normalGuidedReconstruction']-crossings['previous']);report['newProperCrossingPairs']=introduced;report['collisionScope']='Changed shoulder faces against complete garment; shared-vertex neighbors excluded. Strict transverse crossings distinguished from touching/coplanar source sheets. This is not full-game collision/physics acceptance.'
    np.savez_compressed(out/'rim-review.npz',movementMm=movement,orderedRimVertex=ordered,refinedArcVertex=rim,curveParameter=param,**saved)
    report['inputHashes']={str(q):digest(q) for q in [BASE/'reconstruction/normal-map-reference.npz',path,out/'analysis.json',out/'reconstruction/boundary-reconstruction-report.json',Path('outputs/scorpion-rim-diagnosis-v1/rim-lineage.npz')]}
    (out/'review-report.json').write_text(json.dumps(report,indent=2)+'\n')
    cfg=json.loads((BASE.parent/'config.json').read_text());field=GearNormalField(s,cfg['snapshot'],cfg['assets']);material=s['sourceMaterial'][s['sourceFace']];signs={int(k):v['axisSigns'] for k,v in json.loads(Path('outputs/scorpion-material-normal-check-v1/report.json').read_text())['sourceFrameCalibration'].items()};old_mat=MaterialSampler(s,field,rebuilt_frames(old,t,s['uv'],material,signs));new_mat=MaterialSampler(s,field,rebuilt_frames(new,t,s['uv'],material,signs));analysis=json.loads((out/'analysis.json').read_text());skin=np.zeros(len(t),bool);skin[np.asarray(analysis['skinFace'],int)]=True;colors=np.where(skin[:,None],[111,173,195],[220,180,115]);region=flat[t[reg==6]];lo=region.min((0,1))-15;hi=region.max((0,1))+15;roi=np.all(flat[t].max(1)>=lo,axis=1)&np.all(flat[t].min(1)<=hi,axis=1);ids=np.flatnonzero(roi);points=np.r_[flat[np.unique(t[roi])],old[np.unique(t[roi])],new[np.unique(t[roi])]];font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20)
    for mapped,filename in [(True,'rim-normal-map-comparison.png'),(False,'rim-geometry-comparison.png')]:
        image=Image.new('RGB',(1560,950),'#18202a');draw=ImageDraw.Draw(image)
        for row,view in enumerate(['side','front']):
            bounds=bounds_for(points,view)
            for col,(title,q) in enumerate([('Original'+(' + normals' if mapped else ' geometry'),flat),('Previous reconstruction',old),('Normal-guided reconstruction',new)]):
                def sampler(face,bc):
                    f=ids[face]
                    if col==1:return old_mat.sample(f,bc)
                    if col==2:return new_mat.sample(f,bc)
                    return field.sample(s['sourceFace'][f],np.einsum('ni,nij->nj',bc,s['sourceBarycentric'][f]))
                layer,_,_=raster(q[t[roi]],view,bounds,(520,390),vertex_normals=normals(q,t)[t[roi]],normal_sampler=sampler if mapped else None,face_colors=colors[roi],tight_bounds=True);image.paste(layer,(col*520,row*440+38));draw.text((col*520+8,row*440+7),view.title()+' / '+title,font=font,fill='white')
        draw.text((12,890),'Boundary curve built from source normal-map tangency inside reconstruction; no post-process smoothing.',font=font,fill='white');draw.text((12,922),'Matched cameras. '+('Original texture and strength on every column; reconstructed UV frames.' if mapped else 'Geometry normals only on every column.'),font=font,fill='white');image.save(out/filename)
    print(json.dumps({key:report[key] for key in ['maximumRimMovementMm','nativeVertexMovementMm','outsideSelectedShoulderMovementMm','curveConditionReplayErrorMm','rim','newProperCrossingPairs']},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
