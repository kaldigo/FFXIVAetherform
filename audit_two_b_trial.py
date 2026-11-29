"""Record held-out normal accuracy, cuff sections, and unresolved refit defects."""
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from reference_surface import areas,unit
from reconstruct_gear_normals import GearNormalField
from refit_two_b_trial import OUT
from review_two_b_trial import SNAPSHOT
from refine_hybrid_uv_map import plane_bind
from compare_af_bases import closest_surface
from clean_reference import normals
from mesh_crossings import crossing_pairs

def section(tri,y,side):
    keep=(tri[:,:,1].min(1)<=y)&(tri[:,:,1].max(1)>=y)&(tri[:,:,0].mean(1)*side>0);p=tri[keep];points=[]
    for f in p:
        hits=[]
        for i,j in [(0,1),(1,2),(2,0)]:
            if abs(f[j,1]-f[i,1])<1e-12:continue
            t=(y-f[i,1])/(f[j,1]-f[i,1])
            if 0<=t<=1:hits.append(f[i]+t*(f[j]-f[i]))
        if len(hits)==2:points.append(hits)
    return np.array(points)

def run():
    g=np.load(OUT/'reconstruction/normal-map-reference.npz');source=np.load(OUT/'reconstruction/source-reference.npz');f=GearNormalField(source,SNAPSHOT,OUT/'assets');m=np.load(OUT/'geometry-filtered.npz');guide=np.load(OUT/'af-curved-leg-guide.npz');t=m['triangles'];p=m['position'];skin=m['group']=='legs_skin';rimloops=[np.array(x)for x in json.loads((OUT/'rim-guide-report.json').read_text())['rimLoops']]
    # Sample locations held out from the centroid equations in normal integration.
    geom=unit(np.cross(g['position'][t[:,1]]-g['position'][t[:,0]],g['position'][t[:,2]]-g['position'][t[:,0]]));angles=[];weights=[]
    for sample in [[2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]]:
        bc=np.einsum('i,fij->fj',sample,g['sourceBarycentric']);target=f.sample(g['sourceFace'],bc);angles.extend(np.degrees(np.arccos(np.clip(np.sum(target*geom,axis=1),-1,1))));weights.extend(areas(g['flatPosition'][t]))
    angles=np.array(angles);weights=np.array(weights);report=dict(heldOutNormalRmsDegrees=float(np.sqrt(np.mean(angles**2))),heldOutAreaWeightedNormalRmsDegrees=float(np.sqrt(np.average(angles**2,weights=weights))),sections=[])
    im=Image.new('RGB',(1500,800),'#18202a');draw=ImageDraw.Draw(im);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',22)
    for col,loop in enumerate(rimloops):
        side=int(np.sign(p[loop,0].mean()));y=float(p[loop,1].max()+8);reference=section(guide['position'][guide['triangles']],y,side);fitted=section(p[t[skin]],y,side);samples=fitted.mean(1)
        nearest,_,_=plane_bind(samples[:,[1,0,2]],guide['position'][:,[1,0,2]],guide['triangles'],np.full(len(guide['triangles']),'legs'));distance=np.linalg.norm(nearest[:,[1,0,2]]-samples,axis=1);report['sections'].append(dict(side=side,yMm=y,samples=len(samples),skinSectionDistanceFromCurvedAfMm=dict(rms=float(np.sqrt(np.mean(distance**2))),maximum=float(distance.max()))))
        bounds=np.r_[reference.reshape(-1,3),fitted.reshape(-1,3)][:,[0,2]];lo=bounds.min(0)-10;hi=bounds.max(0)+10;scale=min(650/(hi[0]-lo[0]),580/(hi[1]-lo[1]))
        def xy(q):return col*750+375+(q[0]-(lo[0]+hi[0])/2)*scale,385-(q[2]-(lo[1]+hi[1])/2)*scale
        for segments,color,width in [(reference,'#ffc077',5),(fitted,'#78e2ce',2)]:
            for a,b in segments:draw.line([xy(a),xy(b)],fill=color,width=width)
        draw.text((col*750+20,20),('Left'if side<0 else'Right')+' thigh / above stocking top',font=font,fill='white');draw.text((col*750+20,55),f'Y = {y:.2f} mm; section error max {distance.max():.3f} mm',font=font,fill='white')
    draw.text((20,735),'Gold: curved AF body guide. Mint: fitted gear skin section. No flat rim plane is imposed.',font=font,fill='white');im.save(OUT/'stocking-skin-sections.png')
    (OUT/'reconstruction-and-cuff-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
    tri=p[t];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);length=np.linalg.norm(cross,axis=1);_,ff,bb=closest_surface(tri[skin].mean(1),guide['position'][guide['triangles']]);gn=normals(guide['position'],guide['triangles']);sn=np.einsum('ni,nij->nj',bb,gn[guide['triangles'][ff]]);dot=np.einsum('ni,ni->n',cross[skin]/length[skin,None],sn);opposed=np.flatnonzero(skin)[dot<0]
    pairs=crossing_pairs(tri,tri,self_faces=t);np.save(OUT/'trial-intersection-pairs.npy',pairs)
    geometry=dict(skinOpposedAfSurfaceNormals=len(opposed),collapsedTriangles=int((length<1e-9).sum()),inclusiveSelfIntersectionPairs=len(pairs),skinFacesWithOpposedNormals=opposed.tolist(),status='Experimental static refit; unresolved crotch faults, not production-ready')
    (OUT/'geometry-audit.json').write_text(json.dumps(geometry,indent=2)+'\n');print('Geometry audit:',geometry['skinOpposedAfSurfaceNormals'],'opposed skin triangles;',len(pairs),'inclusive crossing pairs',flush=True)
    # A dedicated close-up avoids requiring a zoom into the full comparison sheet.
    from surface_diagnostics import raster
    palette=np.array([[111,173,195],[220,180,115],[83,111,151]]);colors=palette[g['sourceMaterial'][g['sourceFace']]];im=Image.new('RGB',(1800,720),'#18202a');draw=ImageDraw.Draw(im)
    variants=[('4x vanilla reconstruction',g['position']),('AF raw field + skin fit',np.load(OUT/'geometry-raw.npz')['position']),('AF filtered + rim guide',p)]
    for row,view in enumerate(['front','back']):
        for col,(label,vertices)in enumerate(variants):
            layer,_,_=raster(vertices[t],view,(-180,180,755,890),(600,300),vertex_normals=normals(vertices,t)[t],face_colors=colors);im.paste(layer,(col*600,row*350+40));draw.text((col*600+12,row*350+8),view+' / '+label,font=font,fill='white')
    im.save(OUT/'stocking-tops-closeup.png')

if __name__=='__main__':run()
