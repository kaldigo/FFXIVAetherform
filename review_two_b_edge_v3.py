"""Matched geometry reviews for skin-relief smoothness and pinned panty curves."""
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from refit_two_b_edge_v3 import OUT
from redo_two_b_offsets import OUT as V2,OLD,SNAPSHOT
from diagnose_two_b_v2 import OUT as DIAG
from reconstruct_gear_normals import GearNormalField
from reference_surface import areas
from clean_reference import normals
from surface_diagnostics import raster
from refit_two_b_trial import operator
import build_hybrid_uv_map as h

def face_angles(v,t,pair):
    tri=v[t];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);n/=np.linalg.norm(n,axis=1)[:,None]
    return np.degrees(np.arccos(np.clip(np.sum(n[pair[:,0]]*n[pair[:,1]],axis=1),-1,1)))

def run():
    source=np.load(OLD/'reconstruction/source-reference.npz');old=np.load(V2/'reconstruction/normal-map-reference.npz');g=np.load(OUT/'reconstruction/normal-map-reference.npz');m=np.load(OUT/'refit.npz');a=np.load(OUT/'attachments.npz');oldcontrol=np.load(DIAG/'ablations.npz')['bodyRotation'];t=g['triangles'];p=g['position'];base=g['authoredCurveBaseline'];q=m['position'];palette=np.array([[111,173,195],[220,180,115],[83,111,151]]);colors=palette[g['sourceMaterial'][g['sourceFace']]];source_colors=palette[source['sourceMaterial']];field=GearNormalField(source,SNAPSHOT,OLD/'assets');font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21)
    groups={
      'reconstruction-smoothness-comparison.png':[
       ('Original + normal map',source['sourcePosition'],None,field.sample,source_colors),
       ('V2 rough reconstruction',old['position'][t],normals(old['position'],t)[t],None,colors),
       ('V3 smooth reconstruction',p[t],normals(p,t)[t],None,colors)],
      'edge-refit-comparison.png':[
       ('Vanilla reconstruction',p[t],normals(p,t)[t],None,colors),
       ('AF rotation control',oldcontrol[t],normals(oldcontrol,t)[t],None,colors),
       ('AF final trial',q[t],normals(q,t)[t],None,colors)],
      'edge-constraint-isolation.png':[
       ('Vanilla source curve',p[t],normals(p,t)[t],None,colors),
       ('V3 / before edge constraint',a['initialBodyRotationPosition'][t],normals(a['initialBodyRotationPosition'],t)[t],None,colors),
       ('V3 / after edge constraint',q[t],normals(q,t)[t],None,colors)]}
    views=[('front',(-180,180,790,1000),'Front',350),('back',(-180,180,790,1000),'Rear',350),('side',(-125,135,790,930),'Side',300)]
    for name,columns in groups.items():
        im=Image.new('RGB',(1800,1170),'#18202a');draw=ImageDraw.Draw(im);y=0
        for view,bounds,label,height in views:
            for col,(title,tri,n,sampler,color)in enumerate(columns):
                layer,_,_=raster(tri,view,bounds,(600,height),vertex_normals=n,normal_sampler=sampler,face_colors=color);im.paste(layer,(col*600,y+35));draw.text((col*600+10,y+7),label+' / '+title,font=font,fill='white')
            y+=height+35
        draw.text((15,1120),'All native bulge/profile controls protected. UV-backed attachment points and offset targets remain fixed.',font=font,fill='white');im.save(OUT/name)
    im=Image.new('RGB',(1500,1500),'#18202a');draw=ImageDraw.Draw(im)
    for col,(label,vertices)in enumerate([('Body-rotation control',oldcontrol),('V3 edge-preserving refit',q)]):
        for row,view in enumerate(['front','back']):
            layer,_,_=raster(vertices[t],view,(-190,190,130,1070),(750,690),vertex_normals=normals(vertices,t)[t],face_colors=colors);im.paste(layer,(col*750,row*740+40));draw.text((col*750+15,row*740+10),view+' / '+label,font=font,fill='white')
    im.save(OUT/'full-refit-comparison.png')
    im=Image.new('RGB',(1800,620),'#18202a');draw=ImageDraw.Draw(im);bounds=(-65,65,845,970);scale=min(600/130,520/125);edge=a['edgeVertex'];mark=edge[a['uvBackedVertex'][edge]&(p[edge,2]>0)]
    for col,(label,vertices)in enumerate([('Previous body-rotation control',oldcontrol),('V3 / smoothness only',a['initialBodyRotationPosition']),('V3 / edge shape preserved',q)]):
        layer,_,_=raster(vertices[t],'front',bounds,(600,520),vertex_normals=normals(vertices,t)[t],face_colors=colors);d=ImageDraw.Draw(layer)
        for vertex in mark:
            x=300+vertices[vertex,0]*scale;y=260-(vertices[vertex,1]-907.5)*scale;d.ellipse((x-2,y-2,x+2,y+2),fill='#78f0e0')
        im.paste(layer,(col*600,40));draw.text((col*600+12,8),label,font=font,fill='white')
    draw.text((15,580),'Cyan points: unchanged UV-backed edge vertices. The curve is adjusted between these fixed points.',font=font,fill='white');im.save(OUT/'panty-edge-closeup.png')
    skin=np.zeros(len(p),bool);skin[np.unique(t[g['group']=='legs_skin'])]=True;cuff=skin&(g['nativeFlatControlPosition'][:,1]>815)&(g['nativeFlatControlPosition'][:,1]<855);adj={}
    for f,tri in enumerate(t):
        for i,j in [(0,1),(1,2),(2,0)]:adj.setdefault(tuple(sorted(tri[[i,j]])),[]).append(f)
    pair=np.array([hits for edge,hits in adj.items()if len(hits)==2 and cuff[list(edge)].all()]);fixed=g['fixedProfileVertex'];free=cuff.copy();free[fixed]=False;rough={}
    for label,vertices in [('authored_baseline',base),('V2',old['position']),('V3',p)]:rough[label]=h.stats(face_angles(vertices,t,pair))
    skinL,mass=operator(base,t[g['group']=='legs_skin']);direction=normals(base,t);residual={}
    for label,vertices in [('V2',old['position']),('V3',p)]:
        height=np.sum((vertices-base)*direction,axis=1);lap=skinL@height;residual[label]=dict(cuffReliefMm=h.stats(np.linalg.norm(vertices[free]-base[free],axis=1)),heightBendingEnergy=float(np.sum(lap*lap/mass)))
    af=np.load(h.AF);mean=areas(af['position'][af['triangles'][af['group']=='legs']]).mean();result=dict(cuffAdjacentFacetAnglesDegrees=rough,skinRelief=residual,protectedProfileMaximumMovementMm=float(np.linalg.norm(p[fixed]-base[fixed],axis=1).max()),reconstructedAfDensityFactor=float(len(t)/areas(p[t]).sum()*mean),resizedAfDensityFactor=float(len(t)/areas(q[t]).sum()*mean),sourceAngleDegrees=float(np.degrees(np.arctan2(*(p[11114]-p[307])[[1,0]]))),initialFixedEndpointAngleDegrees=float(np.degrees(np.arctan2(*(a['initialBodyRotationPosition'][11114]-a['initialBodyRotationPosition'][307])[[1,0]]))),finalFixedEndpointAngleDegrees=float(np.degrees(np.arctan2(*(q[11114]-q[307])[[1,0]]))))
    (OUT/'comparison-audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':run()
