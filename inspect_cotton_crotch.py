"""Localize Cotton crotch pose reversals and actual crossing segments."""
import copy,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from review_cotton_poses import MODEL,POSES
from body_motion import load_rig,vertex_weights,deformation_metrics
from reconstruct_gear_normals import GearNormalField
from render_garment_materials import calibration,material_frames
from compare_rebuilt_material_normals import MaterialSampler
from reference_surface import unit
from surface_diagnostics import raster
from inspect_remaining_clips import basis,first_hit
from garment_analysis import digest
from mesh_crossings import crossing_pairs

def segment_points(a,b):
    lists=[[] for _ in a]
    for first,second in [(a,b),(b,a)]:
        for i,j in [(0,1),(1,2),(2,0)]:
            p=first[:,i];d=first[:,j]-p;e1=second[:,1]-second[:,0];e2=second[:,2]-second[:,0]
            h=np.cross(d,e2);det=np.sum(e1*h,axis=1);valid=abs(det)>1e-10;inv=np.zeros(len(det));inv[valid]=1/det[valid]
            v=p-second[:,0];u=np.sum(v*h,axis=1)*inv;c=np.cross(v,e1);vv=np.sum(d*c,axis=1)*inv;t=np.sum(e2*c,axis=1)*inv
            valid&=(u>=-1e-8)&(vv>=-1e-8)&(u+vv<=1+1e-8)&(t>=-1e-8)&(t<=1+1e-8)
            for k in np.flatnonzero(valid):lists[k].append(p[k]+t[k]*d[k])
    return [np.asarray(x) for x in lists]

def run():
    out=Path('outputs/cotton-crotch-detail-v1')
    if out.exists():raise ValueError('Use a fresh output directory')
    out.mkdir(parents=True);root=Path('outputs/cotton-contact-pose-v1')/MODEL;run=root/'run'
    s=dict(np.load(run/'reconstruction/normal-map-reference.npz'));a=json.loads((run/'analysis.json').read_text());skin=np.zeros(len(s['triangles']),bool);skin[a['skinFace']]=True
    native_skin=np.isin(np.arange(len(s['sourcePosition'])),np.unique(s['sourceFace'][skin]));native=dict(position=s['sourcePosition'].reshape(-1,3),triangles=np.arange(s['sourcePosition'].size//3).reshape(-1,3),weights=s['sourceWeights'],boneNames=s['boneNames'])
    paths=[run/'reconstruction/normal-map-reference.npz',Path('outputs/ten-shared-join-rerun-v1')/MODEL/'run/deformation/mesh.npz',run/'deformation/mesh.npz'];hashes={str(p):digest(p) for p in paths}
    ds=[('Original vanilla',native,native_skin),('Latest vanilla 4x',s,skin),('Saved AF refit',dict(np.load(paths[1])),skin),('Latest AF refit',dict(np.load(paths[2])),skin)]
    cfg=json.loads((root/'config.json').read_text());field=GearNormalField(s,cfg['snapshot'],cfg['assets']);signs=calibration(s,field);rig=load_rig();font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',18);rows=[]
    views=[('Low rear',[0,-.5,-1]),('Under / rear',[0,-1,-.35])]
    for pose in [POSES[1],POSES[2]]:
        image=Image.new('RGB',(2000,950),'#18202a');draw=ImageDraw.Draw(image);draw.text((12,8),pose['id'].title()+' legs / crotch closeups / original normal maps ON',font=font,fill='white')
        for col,(label,d,sk) in enumerate(ds):
            p=d['position'];t=d['triangles'];q,blend=rig.skin(p,vertex_weights(d),d['boneNames'],rig.world(pose,.5));colors=np.where(sk[:,None],[111,173,195],[220,180,115]);centre=p[t].mean(1);region=(abs(centre[:,0])<110)&(centre[:,1]>790)&(centre[:,1]<960)
            met=deformation_metrics(p,q,t,blend);folds=np.flatnonzero(region&(met['signedArea']<=0));cloth=np.flatnonzero(region&~sk);skinids=np.flatnonzero(sk)
            cp=q[t[cloth]];sp=q[t[skinids]];cp=cp.mean(1)[:,None]+.99999*(cp-cp.mean(1)[:,None]);sp=sp.mean(1)[:,None]+.99999*(sp-sp.mean(1)[:,None]);pairs=crossing_pairs(cp,sp)
            segments=segment_points(cp[pairs[:,0]],sp[pairs[:,1]]) if len(pairs) else []
            segments=[x for x in segments if len(x)>=2];mid=np.array([x.mean(0) for x in segments]);length=[float(np.linalg.norm(x[:,None]-x[None,:],axis=2).max()) for x in segments]
            if col==0:
                sampler=copy.copy(field);B=blend.reshape(-1,3,3,3)
                for k in ['n','t','b']:setattr(sampler,k,unit(np.einsum('fcij,fcj->fci',B,getattr(field,k))))
            else:sampler=MaterialSampler(s,field,material_frames(q,t,s,field,signs)[0])
            r=dict(pose=pose['id'],mesh=label,foldFaces=folds.tolist(),foldNativeFaces=(folds if col==0 else s['sourceFace'][folds]).tolist(),foldCentresMm=q[t[folds]].mean(1).tolist(),crossingSegments=len(segments),maximumCrossingSegmentLengthMm=max(length,default=0),views={})
            for row,(name,direction) in enumerate(views):
                B=basis(direction);c=np.array([0.,855.,-48.])@B;bounds=(c[0]-72,c[0]+72,c[1]-57,c[1]+57)
                def sample(f,b,sampler=sampler,B=B):return sampler.sample(f,b)@B
                layer,pix,_=raster(q[t]@B,'front',bounds,(500,390),normal_sampler=sample,face_colors=colors,tight_bounds=True)
                image.paste(layer,(500*col,70+435*row));draw.text((500*col+8,42+435*row),name+' / '+label,font=font,fill='white')
                visible=np.unique(pix[pix>=0]);rays=[first_hit(point+1e-4*unit(direction),np.asarray(direction,float),q[t]) for point in mid]
                r['views'][name]=dict(visibleFoldFaces=np.intersect1d(visible,folds).tolist(),crossingMidpointsWithClearRay=sum(not x['blocked'] for x in rays),crossingRayOcclusionDistancesMm=[x.get('distanceMm') for x in rays])
            draw.text((500*col+8,915),str(len(folds))+' reversed crotch faces',font=font,fill='white');rows.append(r)
        image.save(out/(pose['id']+'-detail.png'))
    assert hashes=={str(p):digest(p) for p in paths};(out/'report.json').write_text(json.dumps(dict(cases=rows,inputHashes=hashes,scope='Full-garment depth-tested closeups. Crossing segments use slightly shrunken triangles to remove ordinary edge contacts. Ray visibility is sampled at crossing segment midpoints, not exhaustive visibility coverage.'),indent=2)+'\n')
    for r in rows:print(r['pose'],r['mesh'],'folds',len(r['foldFaces']),'max segment',r['maximumCrossingSegmentLengthMm'],'visible folds',{k:v['visibleFoldFaces'] for k,v in r['views'].items()},'visible crossings',{k:v['crossingMidpointsWithClearRay'] for k,v in r['views'].items()})

if __name__=='__main__':run()
