"""Matched-lighting 2B reconstruction/refit and stocking-rim diagnostics."""
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import gaussian_filter1d
from clean_reference import normals
from reconstruct_gear_normals import GearNormalField
from surface_diagnostics import raster
from refit_two_b_trial import OUT

SNAPSHOT='../.work/resolver-representation-20261118/assets/c0201e0649_dwn.json'

def loops(edges):
    adjacency={}
    for a,b in edges:adjacency.setdefault(int(a),[]).append(int(b));adjacency.setdefault(int(b),[]).append(int(a))
    result=[];remaining=set(adjacency)
    while remaining:
        start=min(remaining);nodes=[start];previous=-1;current=start
        while True:
            options=[v for v in adjacency[current]if v!=previous]
            if not options:break
            following=options[0]
            if following==start:break
            if following in nodes:break
            nodes.append(following);previous,current=current,following
        remaining-=set(nodes);result.append(np.array(nodes))
    return result

def run():
    source=np.load(OUT/'reconstruction/source-reference.npz');g=np.load(OUT/'reconstruction/normal-map-reference.npz');raw=np.load(OUT/'geometry-raw.npz');filtered=np.load(OUT/'geometry-filtered.npz');t=g['triangles'];p=g['position'];fields=np.load(OUT/'transfer-fields.npz');field=GearNormalField(source,SNAPSHOT,OUT/'assets')
    palette=np.array([[111,173,195],[220,180,115],[83,111,151]]);color=palette[g['sourceMaterial'][g['sourceFace']]];source_color=palette[source['sourceMaterial']]
    columns=[('Vanilla / actual normals',source['sourcePosition'],None,field.sample,source_color),('Reconstructed / 4x AF',p[t],normals(p,t)[t],None,color),('AF / raw field + skin fit',raw['position'][t],normals(raw['position'],t)[t],None,color),('AF / filtered + rim guide',filtered['position'][t],normals(filtered['position'],t)[t],None,color)]
    rows=[('front',(-190,190,130,1070),'Full front',650),('back',(-190,190,130,1070),'Full rear',650),('front',(-180,180,755,900),'Stocking tops / front',270),('back',(-180,180,755,900),'Stocking tops / rear',270)]
    height=sum(row[3]+40 for row in rows)+50;im=Image.new('RGB',(2080,height),'#18202a');draw=ImageDraw.Draw(im);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20)
    y=0
    for view,bounds,label,h in rows:
        for col,(title,tri,normal,sampler,colors)in enumerate(columns):
            layer,_,_=raster(tri,view,bounds,(520,h),vertex_normals=normal,normal_sampler=sampler,face_colors=colors);im.paste(layer,(520*col,y+35));draw.text((col*520+12,y+6),label+' / '+title,font=font,fill='white')
        y+=h+40
    draw.text((15,y+8),'Teal skin / gold briefs and bands / blue stockings. Reconstructed and fitted columns use geometry normals only.',font=font,fill='white');im.save(OUT/'reconstruction-and-refit.png')
    rimloops=[np.array(loop)for loop in json.loads((OUT/'rim-guide-report.json').read_text())['rimLoops']];report=[]
    for loop in rimloops:
        q=p[loop]
        row=dict(vertices=len(loop),sourceBounds=[q.min(0).tolist(),q.max(0).tolist()],variants={})
        for label,position in [('source',p),('raw',raw['position']),('filtered',filtered['position'])]:
            curve=position[loop];edge=np.linalg.norm(np.roll(curve,-1,axis=0)-curve,axis=1);arc=np.r_[0,np.cumsum(edge)];u=np.linspace(0,arc[-1],256,endpoint=False)
            samples=np.stack([np.interp(u,arc,np.r_[curve[:,axis],curve[0,axis]])for axis in range(3)],axis=1);smooth=gaussian_filter1d(samples,sigma=8,axis=0,mode='wrap');residual=samples-smooth
            row['variants'][label]=dict(lengthMm=float(edge.sum()),heightRangeMm=float(np.ptp(curve[:,1])),highFrequencyHeightRmsMm=float(np.sqrt(np.mean(residual[:,1]**2))),highFrequency3dRmsMm=float(np.sqrt(np.mean(np.sum(residual**2,axis=1)))))
        report.append(row)
    (OUT/'stocking-rim-review.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':run()
