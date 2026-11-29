"""Inspect original skin UVs and diagnostic left/right unfolding; no asset edits."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from reference_surface import load_snapshot,field
from transfer_landmarks import read_points


def unfold(uv,position):
    result=uv.copy();u=np.mod(result[...,0],1.)
    side=position.mean(1)[:,0]>1e-2
    result[...,0]=np.where(side[:,None],.5+u/2,.5-u/2)
    return result


def edges(uv):
    e=np.round(uv[:,[[0,1],[1,2],[2,0]]].reshape(-1,2,2),6)
    swap=(e[:,0,0]>e[:,1,0])|((e[:,0,0]==e[:,1,0])&(e[:,0,1]>e[:,1,1]))
    e[swap]=e[swap,::-1]
    return np.unique(e.reshape(-1,4),axis=0).reshape(-1,2,2)


def run():
    out=Path('outputs/vanilla-bibo-uv-review');out.mkdir(exist_ok=True)
    ref=np.load('outputs/vanilla-reference-v1/vanilla-reference.npz');ids=ref['sourceIdentity'];uv=np.zeros((len(ids),3,2));p=ref['sourcePosition'];valid=ids[:,1]=='0';cloth=ids[:,1]=='1'
    raw={}
    for slot,file in [('top','stock-top.json'),('legs','stock-dwn.json')]:
        s,data,meshes=load_snapshot(Path('../.work/uv-stock-lines-20261119/decoded')/file)
        for mid in [0,1]:
            m=next(x for x in meshes if x['id']==mid);t=np.frombuffer(data,'<u2',m['indexCount'],m['indexOffset']).reshape(-1,3);a=field(data,m,4)[t,:2]
            selected=(ids[:,0]==slot)&(ids[:,1]==str(mid));uv[selected]=a[ids[selected,2].astype(int)//3]
    af=np.load('outputs/af-rear-cleft-v3/af-fitting-reference.npz');vu=uv.copy();vu[...,0]%=1;converted=unfold(uv,p)
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21);im=Image.new('RGB',(2340,900),'#182129');draw=ImageDraw.Draw(im)
    def wire(a,col,color):
        for e in edges(a):
            draw.line([(col*780+55+q[0]*670,90+q[1]*670) for q in e],fill=color,width=1)
    for i,title in enumerate(['Vanilla body-skin UV / repeated tile','AF body UV / Bibo material','Unfolded vanilla skin + AF UV']):
        x=i*780;draw.text((x+16,15),title,font=font,fill='white');draw.rectangle((x+55,90,x+725,760),outline='#71818b')
        for f in [.25,.5,.75]:draw.line([(x+55+670*f,90),(x+55+670*f,760)],fill='#303d46');draw.line([(x+55,90+670*f),(x+725,90+670*f)],fill='#303d46')
    wire(vu[valid],0,'#61d8ff');wire(af['uv'],1,'#ffbd70');wire(af['uv'],2,'#bd824c');wire(converted[valid],2,'#61d8ff')
    draw.text((20,810),'Cyan: retained native vanilla body-skin faces   Orange: AF / Bibo   UV V increases downward in this image.',font=font,fill='white')
    draw.text((20,850),'Smallclothes cloth UVs and generated/rebuilt infill are excluded from the skin comparison; their UVs are not a body atlas.',font=font,fill='white');im.save(out/'vanilla-af-bibo-uv-comparison.png')
    # Use the native material witnesses, not interpolated UVs from rebuilt
    # triangles that can straddle skin/cloth charts or repeating tile seams.
    lm=np.load('outputs/vanilla-reference-v1/landmarks/paired-landmarks.npz');parent=lm['sourceParent'];b=lm['sourceMaterialBary'];names=list(lm['names'])
    suv=np.einsum('ni,nij->nj',b,converted[parent]);ns,f,bc=read_points('outputs/af-rear-cleft-v3/AF-Fitting.points.json');lookup={n:i for i,n in enumerate(ns)};ix=[lookup[n] for n in names];auv=np.einsum('ni,nij->nj',bc[ix],af['uv'][f[ix]])
    mask=valid[parent];delta=np.linalg.norm(auv-suv,axis=1)
    summary=dict(nativeSkinFaces=int(valid.sum()),nativeClothFaces=int(cloth.sum()),generatedFacesExcluded=int((~valid&~cloth).sum()),nativeSkinLandmarks=int(mask.sum()),clothOrGeneratedLandmarksExcluded=int((~mask).sum()),uvDistanceAfterSideUnfolding=dict(median=float(np.median(delta[mask])),p95=float(np.percentile(delta[mask],95)),maximum=float(delta[mask].max())),scope='Diagnostic UV unfolding only, not a validated anatomical correspondence. Repeated U tiles reduced modulo 1 for inspection. Clothing and rebuilt infill are not treated as body-skin UV evidence.')
    (out/'uv-comparison-report.json').write_text(json.dumps(summary,indent=2)+'\n');np.savez_compressed(out/'uv-landmark-diagnostics.npz',names=names,nativeSkin=mask,vanillaUnfoldedUv=suv,afUv=auv,distance=delta)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':run()
