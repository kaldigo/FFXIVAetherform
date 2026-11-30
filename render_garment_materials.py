"""Matched original/reconstruction/refit views with original material normal maps."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from compare_rebuilt_material_normals import rebuilt_frames,MaterialSampler,uv_derivatives
from reconstruct_gear_normals import GearNormalField
from reference_surface import unit
from clean_reference import normals
from review_garment_batch import bounds_for
from surface_diagnostics import raster
from garment_analysis import digest


def calibration(s,field):
    du,dv,_,valid=uv_derivatives(s['sourcePosition'],s['sourceUv']);signs={}
    for mid in np.unique(field.material):
        select=valid&(field.material==mid)&(np.linalg.norm(du,axis=1)>1e-12)&(np.linalg.norm(dv,axis=1)>1e-12)&(np.linalg.norm(field.t.mean(1),axis=1)>1e-12)&(np.linalg.norm(field.b.mean(1),axis=1)>1e-12)
        if not select.any():signs[int(mid)]=[1.,-1.];continue
        u=np.sum(unit(du[select])*unit(field.t[select].mean(1)),axis=1);v=np.sum(unit(dv[select])*unit(field.b[select].mean(1)),axis=1);signs[int(mid)]=[float(np.sign(np.median(u))),float(np.sign(np.median(v)))]
    return signs


def material_frames(q,t,s,field,signs):
    """Use UV frames, transporting stored source tangents at collapsed UV faces."""
    n=normals(q,t)[t];_,_,_,valid=uv_derivatives(q[t],s['uv']);material=s['sourceMaterial'][s['sourceFace']];tt=np.zeros_like(n);bb=np.zeros_like(n)
    if valid.any():n[valid],tt[valid],bb[valid]=rebuilt_frames(q,t[valid],s['uv'][valid],material[valid],signs,n[valid])
    if (~valid).any():
        ids=np.flatnonzero(~valid);parent=s['sourceFace'][ids];bc=s['sourceBarycentric'][ids]
        old=unit(np.einsum('fci,fij->fcj',bc,field.n[parent]));t0=unit(np.einsum('fci,fij->fcj',bc,field.t[parent]));b0=unit(np.einsum('fci,fij->fcj',bc,field.b[parent]));t0=unit(t0-old*np.sum(old*t0,axis=2)[:,:,None]);hand=np.where(np.sum(np.cross(old,t0)*b0,axis=2)>=0,1.,-1.)
        target=n[ids];v=np.cross(old,target);cos=np.sum(old*target,axis=2);transport=t0+np.cross(v,t0)+np.cross(v,np.cross(v,t0))/np.maximum(1+cos,1e-10)[:,:,None]
        opposite=cos<-.999999
        if opposite.any():
            axis=unit(np.cross(old[opposite],np.eye(3)[np.argmin(abs(old[opposite]),axis=1)]));transport[opposite]=2*axis*np.sum(axis*t0[opposite],axis=1)[:,None]-t0[opposite]
        tt[ids]=unit(transport-target*np.sum(transport*target,axis=2)[:,:,None]);bb[ids]=unit(np.cross(target,tt[ids]))*hand[:,:,None]
    return (n,tt,bb),int((~valid).sum())


def render_case(case):
    folder=Path(case['folder']);root=folder/'run';s=dict(np.load(root/'reconstruction/normal-map-reference.npz'));t=s['triangles'];cfg=json.loads(Path(case['config']).read_text());a=json.loads((root/'analysis.json').read_text());f=np.load(case['finalMesh'])['position'];p=s['position'];field=GearNormalField(s,cfg['snapshot'],cfg['assets']);signs=calibration(s,field)
    palette=[[220,180,115],[105,128,177],[165,137,165],[160,178,132]];colors={};j=0
    for mid in sorted(map(int,a['materialRoles'])):
        if a['materialRoles'][str(mid)]['role']=='skin':colors[mid]=[111,173,195]
        else:colors[mid]=palette[j%len(palette)];j+=1
    native_colors=np.array([colors[int(m)] for m in s['sourceMaterial']]);refined_colors=native_colors[s['sourceFace']];samplers=[];fallback=[]
    for q in [p,f]:
        frames,count=material_frames(q,t,s,field,signs);samplers.append(MaterialSampler(s,field,frames));fallback.append(count)
    points=np.concatenate([p,f,s['sourcePosition'].reshape(-1,3)]);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20);image=Image.new('RGB',(1500,1250),'#18202a');draw=ImageDraw.Draw(image)
    columns=[('Original + normal map',s['sourcePosition'],field.sample,native_colors),('Neutral reconstruction + map',p[t],samplers[0].sample,refined_colors),('AF refit + normal map',f[t],samplers[1].sample,refined_colors)]
    for row,view in enumerate(['front','back','side']):
        bounds=bounds_for(points,view)
        if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
        for col,(label,tri,sampler,cs) in enumerate(columns):
            layer,_,_=raster(tri,view,bounds,(500,340),normal_sampler=sampler,face_colors=cs,tight_bounds=True);image.paste(layer,(500*col,50+375*row));draw.text((500*col+8,18+375*row),view.title()+' / '+label,font=font,fill='white')
    draw.text((12,1160),case['name']+' / 4x neutral reconstruction / saved analysis and constraints.',font=font,fill='white');draw.text((12,1190),'Full original normal maps and strengths in every column. UV tangent frames rebuilt on the current surfaces.',font=font,fill='white');image.save(folder/'shape-comparison.png')
    sheet=Image.new('RGB',(1440,330),'#18202a');d=ImageDraw.Draw(sheet)
    for col,(label,view,tri,sampler,cs) in enumerate([('Original front','front',columns[0][1],field.sample,native_colors),('AF + normals / front','front',f[t],samplers[1].sample,refined_colors),('Original rear','back',columns[0][1],field.sample,native_colors),('AF + normals / rear','back',f[t],samplers[1].sample,refined_colors)]):
        bounds=bounds_for(points,view)
        if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
        layer,_,_=raster(tri,view,bounds,(360,275),normal_sampler=sampler,face_colors=cs,tight_bounds=True);sheet.paste(layer,(360*col,40));d.text((360*col+8,7),label,font=font,fill='white')
    sheet.save(folder/'contact-row.png');report=dict(allColumnsNormalMapped=True,sourceNormalMapStrengths=field.strength,axisSigns=signs,collapsedUvFrameFallbackFaces=dict(reconstruction=fallback[0],refit=fallback[1]),scope='Original material normal textures, unchanged strengths, matched diagnostic lighting. Geometry normals and UV tangent frames rebuilt on each current mesh. Collapsed UV faces transport stored source tangents. Retained source UVs are used for comparable normal sampling, including skin; this is not the game PBR renderer.',inputHashes={str(path):digest(path) for path in [root/'reconstruction/normal-map-reference.npz',Path(case['finalMesh']),Path(case['config'])]})
    (folder/'normal-map-render.json').write_text(json.dumps(report,indent=2)+'\n')
