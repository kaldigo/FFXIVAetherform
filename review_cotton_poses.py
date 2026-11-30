"""Read-only closed/spread Cotton Smalls review on retained native bone weights."""
import argparse,copy,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from body_motion import load_rig,vertex_weights,deformation_metrics
from garment_analysis import digest
from reference_surface import unit,weld
from clean_reference import normals
from reconstruct_gear_normals import GearNormalField
from render_garment_materials import calibration,material_frames
from compare_rebuilt_material_normals import MaterialSampler
from inspect_remaining_clips import basis,first_hit
from compare_af_bases import closest_surface
from reconstruct_normal_map import geometric
from mesh_crossings import crossing_pairs
from surface_diagnostics import raster

MODEL='c0201e0289_dwn'
POSES=[dict(id='neutral',rotations={}),
       dict(id='closed',rotations={'j_asi_a_l':[0,0,-3.],'j_asi_a_r':[0,0,3.]}),
       dict(id='spread',rotations={'j_asi_a_l':[0,0,20.],'j_asi_a_r':[0,0,-20.]})]
VIEWS=[('Front',[0,0,1],(-180,180,745,1045)),
       ('Rear',[0,0,-1],(-180,180,745,1045)),
       ('Underside',[0,-1,0],(-170,170,-125,125))]

def run(batch,output):
    root=Path(batch)/MODEL;previous=Path('outputs/ten-shared-join-rerun-v1')/MODEL;out=Path(output)
    if out.exists():raise ValueError('Use a fresh output directory')
    out.mkdir(parents=True)
    cfg=json.loads((root/'config.json').read_text());result=json.loads((root/'result.json').read_text());oldresult=json.loads((previous/'result.json').read_text())
    paths=[root/'run/reconstruction/normal-map-reference.npz',Path(result['finalMesh']),previous/'run/reconstruction/normal-map-reference.npz',Path(oldresult['finalMesh']),Path('outputs/motion-assets/vanilla-c0201-rig.json')]
    hashes={str(p):digest(p) for p in paths};s=dict(np.load(paths[0]));old=dict(np.load(paths[2]));latest=dict(np.load(paths[1]));saved=dict(np.load(paths[3]))
    assert np.array_equal(s['triangles'],old['triangles'])
    a=json.loads((root/'run/analysis.json').read_text());skin=np.zeros(len(s['triangles']),bool);skin[a['skinFace']]=True
    native_skin=np.isin(np.arange(len(s['sourcePosition'])),np.unique(s['sourceFace'][skin]))
    native=dict(position=s['sourcePosition'].reshape(-1,3),triangles=np.arange(s['sourcePosition'].size//3).reshape(-1,3),weights=s['sourceWeights'],boneNames=s['boneNames'])
    datasets=[('Original vanilla',native,native_skin),('Latest vanilla 4x',s,skin),('Saved AF refit',saved,skin),('Latest AF refit',latest,skin)]
    rig=load_rig();field=GearNormalField(s,cfg['snapshot'],cfg['assets']);signs=calibration(s,field);weights=[vertex_weights(d) for label,d,sk in datasets]
    rest_error=0.
    for (label,d,sk),w in zip(datasets,weights):
        rest,_=rig.skin(d['position'],w,d['boneNames'],rig.rest);np.testing.assert_allclose(rest,d['position'],atol=1e-9)
        rest_error=max(rest_error,float(np.linalg.norm(rest-d['position'],axis=1).max()))
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20);small=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',17)
    overview=Image.new('RGB',(2000,1400),'#18202a');ov=ImageDraw.Draw(overview)
    geometry=Image.new('RGB',(2000,820),'#18202a');gd=ImageDraw.Draw(geometry)
    report=dict(scope='Read-only native-rig linear skinning of original, reconstructed and saved/latest AF Cotton Smalls. Original normal maps at unchanged strengths. Controlled hip adduction/abduction, not native game animation, collision response or live physics. Depth samples are not visibility or penetration-volume measures.',inputHashes=hashes,poses=[],restSkinningMaximumErrorMm=rest_error,existingMeshesUnchanged=True)
    bary=np.array([[1.,0,0],[0,1.,0],[0,0,1.],[.5,.5,0],[0,.5,.5],[.5,0,.5],[1/3]*3])
    for pose in POSES:
        world=rig.world(pose,.5);record=dict(definition=pose,meshes=[])
        sheet=Image.new('RGB',(2000,1250),'#18202a');draw=ImageDraw.Draw(sheet)
        draw.text((12,8),'Cotton Smalls / '+pose['id']+' legs / original normal maps ON',font=font,fill='white')
        for col,((label,d,sk),w) in enumerate(zip(datasets,weights)):
            p=d['position'];t=d['triangles'];q,blend=rig.skin(p,w,d['boneNames'],world)
            colors=np.where(sk[:,None],[111,173,195],[220,180,115]);rest_center=p[t].mean(1)
            region=(abs(rest_center[:,0])<110)&(rest_center[:,1]>790)&(rest_center[:,1]<960)
            cloth=np.flatnonzero(region&~sk);skin_ids=np.flatnonzero(sk)
            point=np.einsum('ci,fij->fcj',bary,q[t[cloth]]).reshape(-1,3)
            _,hit,sb=closest_surface(point,q[t[skin_ids]])
            foot=np.einsum('ni,nij->nj',sb,q[t[skin_ids[hit]]]);n=geometric(q,t);gap=np.sum((point-foot)*n[skin_ids[hit]],axis=1)
            depth=np.where(sb.min(1)>1e-6,np.maximum(-gap,0),0);worst=int(depth.argmax());cf=int(cloth[worst//len(bary)]);sf=int(skin_ids[hit[worst]])
            # Shrink faces to suppress ordinary coincident boundary touches.
            cp=q[t[cloth]];sp=q[t[skin_ids]]
            cp=cp.mean(1)[:,None]+.99999*(cp-cp.mean(1)[:,None]);sp=sp.mean(1)[:,None]+.99999*(sp-sp.mean(1)[:,None])
            pairs=crossing_pairs(cp,sp)
            metrics=deformation_metrics(p,q,t,blend)
            mr=dict(label=label,crotchFaces=int(region.sum()),poseFoldedCrotchFaces=int((region&(metrics['signedArea']<=0)).sum()),poseNearCollapsedCrotchFaces=int((region&(metrics['minStretch']<.05)).sum()),maximumSampleDepthMm=float(depth.max()),samplesBehindOver01Mm=int((depth>.1).sum()),interiorCrossingPairs=len(pairs),worstClothFace=cf,worstSkinFace=sf,worstClothPointMm=point[worst].tolist(),worstSkinFootMm=foot[worst].tolist(),views={})
            if col==0:
                posed_field=copy.copy(field);shaped=blend.reshape(-1,3,3,3)
                for key in ['n','t','b']:setattr(posed_field,key,unit(np.einsum('fcij,fcj->fci',shaped,getattr(field,key))))
                sampler=posed_field
            else:sampler=MaterialSampler(s,field,material_frames(q,t,s,field,signs)[0])
            for row,(view,direction,bounds) in enumerate(VIEWS):
                B=basis(direction)
                def sample(f,b,sampler=sampler,B=B):return sampler.sample(f,b)@B
                layer,pixel_faces,_=raster(q[t]@B,'front',bounds,(500,350),normal_sampler=sample,face_colors=colors,tight_bounds=True)
                sheet.paste(layer,(500*col,78+380*row));draw.text((500*col+8,48+380*row),view+' / '+label,font=small,fill='white')
                visible_faces=np.unique(pixel_faces[pixel_faces>=0]);bad_faces=cloth[np.unique(np.flatnonzero(depth>.1)//len(bary))]
                mr['views'][view]=dict(visibleFlaggedClothFaces=int(np.isin(bad_faces,visible_faces).sum()),peakClothRay=first_hit(point[worst]+1e-4*unit(np.asarray(direction,float)),np.asarray(direction,float),q[t]),peakSkinRay=first_hit(foot[worst]+1e-4*unit(np.asarray(direction,float)),np.asarray(direction,float),q[t]))
            if pose['id']!='neutral':
                row=0 if pose['id']=='closed' else 1
                layer,_,_=raster(q[t],'front',(-450,450,110,1070),(500,600),normal_sampler=sampler.sample,face_colors=colors,tight_bounds=True)
                overview.paste(layer,(500*col,65+650*row));ov.text((500*col+8,30+650*row),pose['id'].title()+' / '+label,font=small,fill='white')
                B=basis([0,-1,0]);vn=unit(np.einsum('fcj,jk->fck',normals(q,t)[t] if col else posed_field.n,B))
                layer,_,_=raster(q[t]@B,'front',VIEWS[2][2],(500,330),vertex_normals=vn,face_colors=colors,tight_bounds=True)
                geometry.paste(layer,(500*col,50+380*row));gd.text((500*col+8,22+380*row),pose['id'].title()+' / '+label,font=small,fill='white')
            record['meshes'].append(mr)
            np.savez_compressed(out/(pose['id']+'-'+str(col)+'-posed.npz'),position=q,triangles=t)
            print(pose['id'],label,'depth',round(mr['maximumSampleDepthMm'],4),'crossings',len(pairs),'folds',mr['poseFoldedCrotchFaces'],flush=True)
        draw.text((12,1220),'Teal: skin. Gold: clothing. Entire garment retained for depth testing; identical pose, camera, lighting and scale per column.',font=small,fill='white');sheet.save(out/(pose['id']+'-comparison.png'));report['poses'].append(record)
    ov.text((12,1350),'Controlled poses: hips inward 3 degrees per leg / outward 20 degrees per leg. Retained weights; no physics or pose repair.',font=small,fill='white');overview.save(out/'legs-overview.png')
    gd.text((12,790),'Underside / normal maps OFF. Fresh geometry normals on dense meshes; authored transformed normals on the original.',font=small,fill='white');geometry.save(out/'crotch-geometry.png')
    assert hashes=={str(p):digest(p) for p in paths}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',default='outputs/cotton-contact-pose-v1');p.add_argument('--output',required=True);a=p.parse_args();run(a.batch,a.output)
