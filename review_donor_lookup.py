"""Compare old and boundary-conforming donor joins against unchanged vanilla 4x."""
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import build_hybrid_uv_map as h
import remap_donor_corners as c
from mesh_crossings import crossing_pairs
from clean_reference import normals

def run():
    old=np.load(c.SOURCE);new=np.load(c.OUT/'mapping.npz');vf=np.load(h.VF);t=new['triangles'];vp=vf['position'];vt=vf['triangles'];p=new['mappedPosition'];prior=old['mappedPosition']
    flags=np.array(json.loads(c.SOURCE.with_name('report.json').read_text())['orientationScreenFlags']);right=flags[prior[t[flags]].mean(1)[:,0]>0];ids=np.unique(t[right]);q=np.r_[p[ids],prior[ids]]
    patch=np.isin(t,ids).any(1)
    for _ in range(2):patch|=np.isin(t,np.unique(t[patch])).any(1)
    im=Image.new('RGB',(1800,1120),'#18202a');draw=ImageDraw.Draw(im);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21)
    for row,(view,axes,title)in enumerate([('front',[0,1],'Front'),('side',[2,1],'Side')]):
        coords=q[:,axes];lo=coords.min(0)-[6,5];hi=coords.max(0)+[6,5];bounds=(lo[0],hi[0],lo[1],hi[1]);size=(600,450);scale=min(600/(hi[0]-lo[0]),450/(hi[1]-lo[1]))
        for col,(label,points,faces)in enumerate([('Vanilla 4x reference',vp,vt),('Previous donor lookup',prior,t[patch]),('Constrained donor lookup',p,t[patch])]):
            layer,_,_=h.raster(points[faces],view,bounds,size,vertex_normals=h.safe_normals(points,faces)[faces]);d=ImageDraw.Draw(layer)
            def xy(a):return 300+(a[axes[0]]-(lo[0]+hi[0])/2)*scale,225-(a[axes[1]]-(lo[1]+hi[1])/2)*scale
            shown=prior if col==1 else p
            if col:
                for f in right:d.line([xy(a)for a in shown[t[f]]]+[xy(shown[t[f,0]])],fill='#ff8094'if col==1 else'#87ecc0',width=2)
            for vertex in ids:
                x,y=xy(shown[vertex]);color='#74d8ff'if new['lockedNativeCornerVertex'][vertex]else'#ffc077';d.ellipse((x-4,y-4,x+4,y+4),fill=color)
            im.paste(layer,(col*600,row*510+45));draw.text((col*600+12,row*510+10),title+' / '+label,font=font,fill='white')
    draw.text((15,1040),'Blue native corners are unchanged. Orange donor corners now remain outside native skin coverage.',font=font,fill='white')
    draw.text((15,1075),'Six right armpit flags shown, including backfaces. All 12 original flags clear on both sides.',font=font,fill='white');im.save(c.OUT/'armpit-before-after.png')
    vn=normals(vp,vt);facet=np.cross(p[t[flags,1]]-p[t[flags,0]],p[t[flags,2]]-p[t[flags,0]]);facet/=np.linalg.norm(facet,axis=1)[:,None]
    sn=np.einsum('fci,fcij->fcj',new['vanillaBary'][t[flags]],vn[vt[new['vanillaFace'][t[flags]]]]);sn/=np.linalg.norm(sn,axis=2)[...,None]
    review=dict(originalFlagFaces=flags.tolist(),originalFlagFacetToCornerSurfaceNormalDots=np.einsum('fci,fi->fc',sn,facet).tolist())
    crossings={}
    for label,position in [('previous',prior),('current',p)]:
        pairs=crossing_pairs(position[t],position[t],self_faces=t);review[label+'NonAdjacentTriangleCrossings']=len(pairs);np.save(c.OUT/(label+'-triangle-crossings.npy'),pairs)
        crossings[label]=set(map(tuple,pairs.tolist()))
        print(label,'nonadjacent triangle crossings',len(pairs),flush=True)
    review['newCrossingPairs']=sorted(crossings['current']-crossings['previous'])
    review['removedCrossingPairs']=sorted(crossings['previous']-crossings['current'])
    (c.OUT/'geometry-review.json').write_text(json.dumps(review,indent=2)+'\n')

if __name__=='__main__':run()
