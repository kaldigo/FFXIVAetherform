"""Locate residual overlap samples, inspect winding and render full-scene closeups.

Exterior views retain the entire garment for depth testing. The explicitly
labelled isolated panel removes surrounding faces and draws both sides.
"""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from compare_af_bases import closest_surface
from reconstruct_normal_map import geometric
from clean_reference import normals
from garment_analysis import digest
from reconstruct_gear_normals import GearNormalField
from render_garment_materials import calibration,material_frames
from compare_rebuilt_material_normals import MaterialSampler
from surface_diagnostics import raster
from reference_surface import unit

SCENES={
    'c0201e0289_dwn':('Cotton Smalls',42.,[('Front / below',[0,-.65,1]),('Underside',[0,-1,0])]),
    'c0201e0038_top':('Holy Rainbow Coatee',30.,[('Rear',[-.3,.1,-1]),('Rear / side',[-1,.05,-1])]),
    'c0201e0773_top':("Hesychast's Cyclas",28.,[('Rear armhole',[.6,-.2,-1]),('Side / below',[1,-.4,-.2])]),
}


def basis(direction):
    z=unit(np.asarray(direction,float));up=np.array([0.,1.,0.])
    if abs(z@up)>.95:up=np.array([0.,0.,1.])
    x=unit(np.cross(up,z));y=unit(np.cross(z,x))
    return np.stack([x,y,z],axis=1)


def first_hit(point,direction,triangles):
    """Two-sided geometric ray test against every garment face; no crop cull."""
    direction=unit(direction);e1=triangles[:,1]-triangles[:,0];e2=triangles[:,2]-triangles[:,0]
    h=np.cross(direction,e2);det=np.sum(e1*h,axis=1);valid=abs(det)>1e-10
    inverse=np.zeros(len(det));inverse[valid]=1/det[valid]
    s=point-triangles[:,0];u=np.sum(s*h,axis=1)*inverse;q=np.cross(s,e1)
    v=np.sum(q*direction,axis=1)*inverse;distance=np.sum(e2*q,axis=1)*inverse
    valid&=(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)&(distance>1e-3)
    ids=np.flatnonzero(valid)
    if not len(ids):return dict(blocked=False)
    face=int(ids[np.argmin(distance[ids])])
    return dict(blocked=True,face=face,distanceMm=float(distance[face]))


def screen_point(point,B,bounds,width=600,height=440):
    p=point@B;xmin,xmax,ymin,ymax=bounds
    scale=min(width/(xmax-xmin),height/(ymax-ymin))
    return np.array([width/2+(p[0]-(xmin+xmax)/2)*scale,
                     height/2-(p[1]-(ymin+ymax)/2)*scale])


def run(output):
    out=Path(output)
    if out.exists():raise ValueError('Use a fresh output directory')
    out.mkdir(parents=True)
    root=Path('outputs/ten-shared-join-rerun-v1')
    cases=json.loads((root/'clearance-comparison.json').read_text())['cases'];reports=[]
    for row in cases:
        model=row['model']
        if model not in SCENES:continue
        title,radius,views=SCENES[model];folder=root/model
        result=json.loads((folder/'result.json').read_text());cfg=json.loads((folder/'config.json').read_text())
        paths=[folder/'run/reconstruction/normal-map-reference.npz',Path(result['finalMesh']),folder/'run/analysis.json',folder/'run/bindings/bindings.npz']
        hashes={str(p):digest(p) for p in paths};s=dict(np.load(paths[0]));q=np.load(paths[1])['position'];t=s['triangles']
        a=json.loads(paths[2].read_text());binding=np.load(paths[3]);skin=np.zeros(len(t),bool);skin[a['skinFace']]=True
        faces=np.flatnonzero(np.isin(s['sourceFace'],row['sampledNativeClothFaces']))
        bary=np.array([[1.,0,0],[0,1.,0],[0,0,1.],[.5,.5,0],[0,.5,.5],[.5,0,.5],[1/3]*3])
        points=np.einsum('ci,fij->fcj',bary,q[t[faces]]).reshape(-1,3)
        skinids=np.flatnonzero(skin);_,hit,sb=closest_surface(points,q[t[skinids]])
        foot=np.einsum('ni,nij->nj',sb,q[t[skinids[hit]]]);n=geometric(q,t)
        gap=np.sum((points-foot)*n[skinids[hit]],axis=1);depth=np.where(sb.min(1)>1e-6,np.maximum(-gap,0),0)
        bad=np.flatnonzero(depth>.1);worst=int(depth.argmax());cf=faces[worst//7];sf=skinids[hit[worst]];cb=bary[worst%7]
        source_bary=cb@s['sourceBarycentric'][cf];source_face=int(s['sourceFace'][cf])
        source_point=source_bary@s['sourcePosition'][source_face]
        source_skin_bary=sb[worst]@s['sourceBarycentric'][sf]
        source_skin_point=source_skin_bary@s['sourcePosition'][s['sourceFace'][sf]]
        source_n=geometric(s['position'],t)
        native_p=s['sourcePosition']
        native_n=unit(np.cross(native_p[:,1]-native_p[:,0],native_p[:,2]-native_p[:,0]))
        expected=unit(np.einsum('nij,nj->ni',binding['bodyRotation'][t[cf]],np.tile(source_n[cf],(3,1))).mean(0))
        dots=np.sum(n[faces[bad//7]]*n[skinids[hit[bad]]],axis=1)
        report=dict(model=model,name=title,depthMm=float(depth[worst]),samplesOver01Mm=len(bad),
                    worstClothFace=int(cf),worstSourceClothFace=source_face,worstSkinFace=int(sf),
                    clothPointMm=points[worst].tolist(),skinFootMm=foot[worst].tolist(),
                    clothNormal=n[cf].tolist(),skinNormal=n[sf].tolist(),
                    clothDotSkinAtWorst=float(n[cf]@n[sf]),clothDotSkinRange=[float(dots.min()),float(dots.max())],
                    originalSourceClothNormal=source_n[cf].tolist(),originalSourceSkinNormal=source_n[sf].tolist(),
                    originalClothDotSkin=float(source_n[cf]@source_n[sf]),
                    nativeOriginalClothNormal=native_n[source_face].tolist(),
                    nativeOriginalClothDotSkin=float(native_n[source_face]@native_n[s['sourceFace'][sf]]),
                    currentClothDotCarriedSourceNormal=float(n[cf]@expected),inputHashes=hashes,
                    samplesScope='Same seven-point sampling and flagged source-face union as the ten-piece audit. Orientation is geometric winding, not texture shading.')
        rays={}
        for name,point,d in [('clothNormal',points[worst],n[cf]),('skinNormal',foot[worst],n[sf])]:
            r=first_hit(point+1e-4*d,d,q[t])
            if r['blocked']:
                f=r['face'];r.update(hitSkin=bool(skin[f]),sourceFace=int(s['sourceFace'][f]),
                                     blockerNormalDotRay=float(n[f]@unit(d)))
            rays[name]=r
        view_rays={}
        for name,d in views:
            d=unit(np.asarray(d,float));r=first_hit(foot[worst]+1e-4*d,d,q[t])
            if r['blocked']:r.update(hitSkin=bool(skin[r['face']]),sourceFace=int(s['sourceFace'][r['face']]))
            r.update(clothFrontFacing=bool(n[cf]@d>0),skinFrontFacing=bool(n[sf]@d>0))
            r['clothPointRay']=first_hit(points[worst]+1e-4*d,d,q[t])
            view_rays[name]=r
        report.update(normalDirectionOcclusion=rays,exteriorViewOcclusion=view_rays)
        all_bad_faces=np.unique(faces[bad//7]);all_skin_faces=np.unique(skinids[hit[bad]])
        vertices=np.unique(t[np.r_[all_bad_faces,all_skin_faces]])
        isolated=np.isin(t,vertices).any(1)
        # Include only the neighbourhood of the peak in the cutaway; exterior
        # panels below always use every triangle in the garment.
        isolated&=np.linalg.norm(q[t].mean(1)-foot[worst],axis=1)<2*radius
        ids=np.flatnonzero(isolated)
        field=GearNormalField(s,cfg['snapshot'],cfg['assets']);signs=calibration(s,field)
        sampler=MaterialSampler(s,field,material_frames(q,t,s,field,signs)[0])
        colors=np.where(skin[:,None],[111,173,195],[220,180,115])
        native_colors=np.where(np.isin(np.arange(len(s['sourcePosition'])),np.unique(s['sourceFace'][skin]))[:,None],
                               [111,173,195],[220,180,115])
        image=Image.new('RGB',(1800,1120),'#18202a');draw=ImageDraw.Draw(image)
        font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21)
        small=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',18)
        draw.text((14,10),title+f' / peak signed overlap {depth[worst]:.3f} mm',font=font,fill='white')
        for r,(view,d) in enumerate(views):
            B=basis(d);centre=foot[worst]@B;oldcentre=source_skin_point@B
            bounds=(centre[0]-radius,centre[0]+radius,centre[1]-radius*.8,centre[1]+radius*.8)
            oldbounds=(oldcentre[0]-radius,oldcentre[0]+radius,oldcentre[1]-radius*.8,oldcentre[1]+radius*.8)
            def original_sample(f,b):return field.sample(f,b)@B
            def current_sample(f,b):return sampler.sample(f,b)@B
            original,_,_=raster(s['sourcePosition']@B,'front',oldbounds,(600,440),normal_sampler=original_sample,
                                face_colors=native_colors,tight_bounds=True)
            current,pixel_faces,_=raster(q[t]@B,'front',bounds,(600,440),normal_sampler=current_sample,
                                        face_colors=colors,tight_bounds=True)
            triangles=q[t[ids]]@B;flipped=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])[:,2]<0
            triangles[flipped]=triangles[flipped][:,[0,2,1]]
            highlight=colors[ids].copy();highlight[np.isin(ids,all_bad_faces)]=[248,105,120]
            cutaway,_,_=raster(triangles,'front',bounds,(600,440),face_colors=highlight,tight_bounds=True)
            top=90+480*r
            for c,(layer,label) in enumerate([(original,'Original / normal map'),(current,'AF / normal map'),
                                              (cutaway,'Isolated faces / two-sided')]):
                image.paste(layer,(600*c,top));draw.text((600*c+12,top-30),view+' / '+label,font=small,fill='white')
                # Both markers denote geometric addresses, including when an
                # exterior layer occludes them; they do not expose hidden faces.
                cp=source_point if c==0 else points[worst]
                sp=source_skin_point if c==0 else foot[worst]
                panel_bounds=oldbounds if c==0 else bounds
                xy=screen_point(cp,B,panel_bounds);sx=screen_point(sp,B,panel_bounds)
                x=600*c+xy[0];y=top+xy[1];xx=600*c+sx[0];yy=top+sx[1]
                draw.line((x,y,xx,yy),fill='#ff637c',width=2)
                draw.ellipse((x-16,y-16,x+16,y+16),outline='#ff637c',width=3)
                draw.line((xx-6,yy,xx+6,yy),fill='#62e7f5',width=2)
                draw.line((xx,yy-6,xx,yy+6),fill='#62e7f5',width=2)
            visible_cloth=int(np.isin(pixel_faces,all_bad_faces).sum());visible_skin=int(np.isin(pixel_faces,all_skin_faces).sum())
            report['exteriorViewOcclusion'][view].update(visibleAffectedClothPixels=visible_cloth,visibleAssociatedSkinPixels=visible_skin)
            px,py=np.rint(screen_point(points[worst],B,bounds)).astype(int)
            picked=int(pixel_faces[np.clip(py,0,439),np.clip(px,0,599)])
            report['exteriorViewOcclusion'][view]['peakPixelSourceFace']=int(s['sourceFace'][picked]) if picked>=0 else None
        draw.text((14,1060),'Teal: skin. Gold: clothing. Red isolated faces: sampled cloth. Circle: cloth sample; cyan cross: paired skin point.',font=small,fill='white')
        draw.text((14,1088),'Exterior panels retain the whole garment for occlusion. Original normal maps ON; isolated panel is a geometry cutaway.',font=small,fill='white')
        image.save(out/(model+'-closeups.png'))
        np.savez_compressed(out/(model+'-samples.npz'),clothPoint=points[bad],skinFoot=foot[bad],depth=depth[bad],
                            clothFace=faces[bad//7],skinFace=skinids[hit[bad]],clothNormal=n[faces[bad//7]],skinNormal=n[skinids[hit[bad]]])
        assert hashes=={str(p):digest(p) for p in paths}
        (out/(model+'-report.json')).write_text(json.dumps(report,indent=2)+'\n');reports.append(report)
        print(json.dumps(report,indent=2),flush=True)
    (out/'report.json').write_text(json.dumps(dict(cases=reports,workingMeshesUnchanged=True),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True)
    run(parser.parse_args().output)
