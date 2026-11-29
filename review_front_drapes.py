"""Audit the retained rear fix and route identified front drapes from supports."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from garment_deformation import route
from garment_pipeline import export
from garment_analysis import digest
from clean_reference import normals
from surface_diagnostics import raster
from review_garment_batch import bounds_for

ROOT=Path('outputs/all-analyzed-drapes-v1')
CASES=[('ao-dai','c0201e6043_top','ao-dai-supported-skirt-bind-pose-v1'),('etoile','c0201e0694_top','etoile-supported-rear-v1'),('credendum','c0201e0818_top','credendum-supported-rear-v1')]


def run():
    if ROOT.exists():raise ValueError('Use a new output directory')
    ROOT.mkdir(parents=True);rows=[];panels=[]
    for name,model,accepted in CASES:
        base=Path('outputs/ten-piece-generic-v2' if name=='etoile' else 'outputs/nine-outfit-current-v1')/model/'run'
        routed=Path('outputs/general-construction-routing-v1/etoile') if name=='etoile' else base/'deformation'
        reference=base/'reconstruction/normal-map-reference.npz';source=np.load(reference);t=source['triangles'];p=source['position'];old=np.load(routed/'mesh.npz')['position'];previous=np.load(Path('outputs')/accepted/'mesh.npz')['position'];construction=np.load(routed/'construction.npz');attachments=np.load(base/'refit/attachments.npz');before=np.load(base/'postprocess/mesh.npz')['position'];policy=Path('construction-'+name+'-all-drapes.json');spec=json.loads(policy.read_text())
        new,masks,report=route(p,t,before,attachments['uvBackedVertex'],construction['operations'],construction['sourceRegion'],spec)
        out=ROOT/name;out.mkdir();mesh=dict(source);mesh['position']=new;export(out,mesh);np.savez_compressed(out/'construction.npz',**masks)
        olddomain=construction['domainFace'];extra=masks['domainFace']&~olddomain;ids=np.unique(t[olddomain]);extraids=np.unique(t[extra]);rearerror=np.linalg.norm(new[ids]-old[ids],axis=1);acceptederror=np.linalg.norm(old[ids]-previous[ids],axis=1)
        edge=np.unique(np.sort(t[extra][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0) if extra.any() else np.empty((0,2),int)
        def strain(q):
            rest=np.linalg.norm(p[edge[:,1]]-p[edge[:,0]],axis=1);length=np.linalg.norm(q[edge[:,1]]-q[edge[:,0]],axis=1)
            return float(np.percentile(abs(length/np.maximum(rest,1e-12)-1)*100,95)) if len(edge) else 0.
        report.update(name=name,additionalDrapeFaces=int(extra.sum()),rearChangeMm=float(rearerror.max()),previousRearVsAcceptedMm=float(acceptederror.max()),frontMovementMm=dict(median=float(np.median(np.linalg.norm(new[extraids]-old[extraids],axis=1))) if len(extraids) else 0.,maximum=float(np.linalg.norm(new[extraids]-old[extraids],axis=1).max()) if len(extraids) else 0.),frontSourceEdgeStrainP95Percent=dict(before=strain(old),after=strain(new)),inputHashes={str(q):digest(q) for q in [reference,routed/'mesh.npz',routed/'construction.npz',base/'postprocess/mesh.npz',policy]})
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');rows.append(report)
        if extra.any():panels.append((name,p,old,new,t,extra))
        print(name,report['additionalDrapeFaces'],report['frontSourceEdgeStrainP95Percent'],report['rearChangeMm'],flush=True)
    (ROOT/'report.json').write_text(json.dumps(rows,indent=2)+'\n')
    image=Image.new('RGB',(1500,len(panels)*540+85),'#18202a');draw=ImageDraw.Draw(image);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20)
    for row,(name,p,old,new,t,selected) in enumerate(panels):
        ids=np.unique(t[selected]);bounds=bounds_for(np.r_[p[ids],old[ids],new[ids]],'front')
        for col,(title,q) in enumerate([('Vanilla reconstruction',p),('Previous / body-driven front',old),('All analyzed drapes / supports',new)]):
            layer,_,_=raster(q[t[selected]],'front',bounds,(500,490),vertex_normals=normals(q,t)[t[selected]],tight_bounds=True);image.paste(layer,(500*col,540*row+38));draw.text((col*500+8,row*540+7),name+' / '+title,font=font,fill='white')
    draw.text((12,len(panels)*540+10),'Identified front panels only. Same camera and light; fresh geometry normals in every column.',font=font,fill='white');draw.text((12,len(panels)*540+40),'Waist, body/skin attachments and interfaces fixed. Existing rear support routing retained.',font=font,fill='white');image.save(ROOT/'front-drape-comparison.png')


if __name__=='__main__':run()
