"""Compare the original normal texture on original and reconstructed geometry.

The rebuilt frame is UV-derived, angle-weighted and orthonormalized. Its UV
axis convention is calibrated against the stored source frame. This is a
diagnostic renderer, not a claim to reproduce the game's tangent generator/PBR.
"""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from reference_surface import unit
from clean_reference import normals
from normal_field import bilinear,tangent_normal
from reconstruct_gear_normals import GearNormalField
from garment_analysis import digest
from diagnose_scorpion_reconstruction import BASE,load_stages,stats
from review_garment_batch import bounds_for
from surface_diagnostics import raster


def uv_derivatives(p,uv):
    e=p[:,1:]-p[:,:1];u=uv[:,1:]-uv[:,:1];det=u[:,0,0]*u[:,1,1]-u[:,0,1]*u[:,1,0];valid=abs(det)>1e-12;den=np.where(valid,det,1)[:,None]
    return (e[:,0]*u[:,1,1,None]-e[:,1]*u[:,0,1,None])/den,(e[:,1]*u[:,0,0,None]-e[:,0]*u[:,1,0,None])/den,det,valid


def rebuilt_frames(position,triangles,uv,material,axis_signs,corner_normal=None):
    p=position[triangles];n=normals(position,triangles)[triangles] if corner_normal is None else corner_normal
    du,dv,det,valid=uv_derivatives(p,uv)
    if not valid.all():raise ValueError('Diagnostic tangent rebuild needs nondegenerate UV triangles')
    signs=np.array([axis_signs[int(m)] for m in material]);du*=signs[:,:1];dv*=signs[:,1:]
    key=np.c_[triangles.ravel(),np.repeat(material,3),uv.reshape(-1,2).round(9),np.repeat(np.sign(det),3),n.reshape(-1,3).round(8)]
    _,inverse=np.unique(key,axis=0,return_inverse=True);count=int(inverse.max()+1);tu=np.zeros((count,3));bv=np.zeros_like(tu)
    weight=[]
    for k in range(3):weight.append(np.arccos(np.clip(np.sum(unit(p[:,(k+1)%3]-p[:,k])*unit(p[:,(k+2)%3]-p[:,k]),axis=1),-1,1)))
    weight=np.stack(weight,1).ravel()
    np.add.at(tu,inverse,np.repeat(unit(du),3,axis=0)*weight[:,None]);np.add.at(bv,inverse,np.repeat(unit(dv),3,axis=0)*weight[:,None])
    tt=tu[inverse].reshape(n.shape);tt=unit(tt-n*np.sum(tt*n,axis=2)[:,:,None]);cross=unit(np.cross(n,tt));bb=bv[inverse].reshape(n.shape);hand=np.where(np.sum(cross*bb,axis=2)>=0,1.,-1.);bb=cross*hand[:,:,None]
    return n,tt,bb


class MaterialSampler:
    def __init__(self,s,field,frames):self.uv=s['uv'];self.material=s['sourceMaterial'][s['sourceFace']];self.field=field;self.n,self.t,self.b=frames
    def sample(self,faces,bary):
        n=unit(np.einsum('ni,nij->nj',bary,self.n[faces]));tt=np.einsum('ni,nij->nj',bary,self.t[faces]);tt=unit(tt-n*np.sum(tt*n,axis=1)[:,None]);cross=unit(np.cross(n,tt));bb=np.einsum('ni,nij->nj',bary,self.b[faces]);bb=cross*np.where(np.sum(cross*bb,axis=1)>=0,1.,-1.)[:,None];uv=np.einsum('ni,nij->nj',bary,self.uv[faces]);result=n.copy()
        for mid,img in enumerate(self.field.maps):
            select=self.material[faces]==mid
            if not select.any():continue
            tn=tangent_normal(bilinear(img,uv[select]),self.field.strength[mid]);result[select]=unit(tt[select]*tn[:,:1]+bb[select]*tn[:,1:2]+n[select]*tn[:,2:])
        return result


def run(output):
    out=Path(output)
    if out.exists():raise ValueError('Use a new diagnostic directory')
    out.mkdir(parents=True);s,p,_=load_stages(BASE);t=s['triangles'];cfg=json.loads((BASE.parent/'config.json').read_text());field=GearNormalField(s,cfg['snapshot'],cfg['assets']);reg=np.load('outputs/scorpion-reconstruction-stages-v1/source-analysis.npz')['sourceRegion'];analysis=json.loads((BASE/'analysis.json').read_text());material=s['sourceMaterial'][s['sourceFace']]
    du,dv,_,valid=uv_derivatives(s['sourcePosition'],s['sourceUv']);signs={};calibration={}
    for mid in np.unique(field.material):
        selected=valid&(field.material==mid);u=np.sum(unit(du)*unit(field.t.mean(1)),axis=1)[selected];v=np.sum(unit(dv)*unit(field.b.mean(1)),axis=1)[selected];signs[int(mid)]=[float(np.sign(np.median(u))),float(np.sign(np.median(v)))];calibration[str(mid)]=dict(tangentDuMedian=float(np.median(u)),binormalDvMedian=float(np.median(v)),axisSigns=signs[int(mid)])
    current=MaterialSampler(s,field,rebuilt_frames(p['separated'],t,s['uv'],material,signs));bc=np.full((len(t),3),1/3)
    authored=field.sample(np.repeat(s['sourceFace'],3),s['sourceBarycentric'].reshape(-1,3),False).reshape(-1,3,3);source_control=MaterialSampler(s,field,rebuilt_frames(p['linear'],t,s['uv'],material,signs,authored))
    original=field.sample(s['sourceFace'],s['sourceBarycentric'].mean(1));angle=lambda x:np.degrees(np.arccos(np.clip(np.sum(original*x,axis=1),-1,1)))
    report=dict(scope='Same source texture and strength, current reconstructed geometry. Rebuilt UV tangent frame with source-calibrated axis convention; diagnostic approximation, not exact game tangent generation or PBR lighting.',sourceFrameCalibration=calibration,sourceGeometryRebuiltFrameControlDegrees=stats(angle(source_control.sample(np.arange(len(t)),bc))),currentWithNormalMapDifferenceDegrees=stats(angle(current.sample(np.arange(len(t)),bc))),inputHashes={str(q):digest(q) for q in [BASE/'reconstruction/normal-map-reference.npz',BASE/'prepared/control.npz',BASE.parent/'config.json']})
    skin=np.zeros(len(t),bool);skin[np.asarray(analysis['skinFace'],int)]=True;colors=np.where(skin[:,None],[111,173,195],[220,180,115]);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21)
    for label,part in [('shoulder',6),('hip-guard',7)]:
        points=p['linear'][t[reg==part]];lo=points.min((0,1))-15;hi=points.max((0,1))+15;roi=np.all(p['linear'][t].max(1)>=lo,axis=1)&np.all(p['linear'][t].min(1)<=hi,axis=1);ids=np.flatnonzero(roi);allpoints=np.r_[p['linear'][np.unique(t[roi])],p['separated'][np.unique(t[roi])]];im=Image.new('RGB',(1560,970),'#18202a');draw=ImageDraw.Draw(im)
        for row,view in enumerate(['front','side']):
            bounds=bounds_for(allpoints,view)
            for col,(title,v) in enumerate([('Original + normal map',p['linear']),('Current / geometry only',p['separated']),('Current + normal map',p['separated'])]):
                def sampler(face,b):
                    fi=ids[face]
                    if col==2:return current.sample(fi,b)
                    bary=np.einsum('ni,nij->nj',b,s['sourceBarycentric'][fi]);return field.sample(s['sourceFace'][fi],bary)
                image,_,_=raster(v[t[roi]],view,bounds,(520,390),vertex_normals=normals(v,t)[t[roi]],normal_sampler=None if col==1 else sampler,face_colors=colors[roi],tight_bounds=True);im.paste(image,(col*520,row*440+38));draw.text((col*520+8,row*440+7),view.title()+' / '+title,font=font,fill='white')
        draw.text((12,890),'Same normal texture and strength. Current-material frame is rebuilt from geometry and UVs.',font=font,fill='white');draw.text((12,923),'This is a tangent-frame diagnostic under matched lighting; no geometry or material files are changed.',font=font,fill='white');im.save(out/(label+'-with-normals.png'))
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);a=parser.parse_args();run(a.output)
