"""Measure selected native detail components without changing trial geometry."""
import argparse,json
from pathlib import Path
import numpy as np
from compare_af_bases import closest_surface
from reference_surface import areas,unit


def shape(a,b):
    ac=a-a.mean(0);bc=b-b.mean(0);u,s,v=np.linalg.svd(ac.T@bc);d=np.eye(3);d[-1,-1]=np.linalg.det(u@v);r=u@d@v
    error=np.linalg.norm(ac@r-bc,axis=1)
    scale=float(np.sum((ac@r)*bc)/np.sum(ac*ac));scaled=np.linalg.norm(scale*ac@r-bc,axis=1)
    return dict(rigidResidualRmsMm=float(np.sqrt(np.mean(error**2))),rigidResidualMaximumMm=float(error.max()),bestUniformScale=scale,scaledRigidResidualRmsMm=float(np.sqrt(np.mean(scaled**2))))


def stats(a):
    return dict(minimum=float(a.min()),median=float(np.median(a)),maximum=float(a.max()))


def render(root,model,source,recon,fit,labels,lab):
    from reconstruct_gear_normals import GearNormalField
    from render_garment_materials import calibration,material_frames,MaterialSampler
    from surface_diagnostics import raster
    from PIL import Image,ImageDraw,ImageFont
    case=root/'new'/model;cfg=json.loads((case/'config.json').read_text())
    field=GearNormalField(source,cfg['snapshot'],cfg['assets']);signs=calibration(source,field)
    visible=np.load(root/'review/components.npz')['visible'];hv=visible[recon['sourceFace']]
    native=source['sourcePosition'];selected=np.isin(lab,labels)
    points=native[selected].reshape(-1,3);lo=points.min(0);hi=points.max(0)
    bounds=(lo[0]-25,hi[0]+25,lo[1]-20,hi[1]+20)
    datasets=[('Original vanilla',native,field.sample,visible,lab)]
    for name,mesh in [('Reconstruction',recon),('AF transfer',fit)]:
        frames,_=material_frames(mesh['position'],mesh['triangles'],recon,field,signs)
        sampler=MaterialSampler(recon,field,frames)
        datasets.append((name,mesh['position'][mesh['triangles']],sampler.sample,hv,lab[recon['sourceFace']]))
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21);im=Image.new('RGB',(1800,850),'#18202a');draw=ImageDraw.Draw(im)
    for col,(name,tri,sampler,shown,regions) in enumerate(datasets):
        ids=np.flatnonzero(shown)
        picture,_,_=raster(tri[ids],'front',bounds,(600,735),normal_sampler=lambda f,b,_ids=ids,_s=sampler:_s(_ids[f],b),face_colors=np.tile([220,180,115],(len(ids),1)),tight_bounds=True)
        im.paste(picture,(600*col,45));draw.text((600*col+12,10),name,font=font,fill='white')
    draw.text((12,789),model+' / selected details / original normal maps ON',font=font,fill='white')
    draw.text((12,820),'Diagnostic run: precompiled construction/support routing unavailable.',font=font,fill='white');im.save(root/'review/flowers-closeup.png')


def run(root,model,labels,host):
    root=Path(root);g=root/'new'/model/'geometry';out=root/'review';components=np.load(out/'components.npz');lab=components['labels']
    source=np.load(g/'prepared/source-reference.npz');recon=np.load(g/'reconstruction/normal-map-reference.npz');fit=np.load(g/'postprocess/mesh.npz');parent=recon['sourceFace'];tri=recon['triangles']
    linear=np.einsum('fci,fij->fcj',recon['sourceBarycentric'],source['sourcePosition'][parent]);stages={'original':linear,'reconstruction':recon['position'][tri],'AF':fit['position'][tri]}
    host_ids=np.flatnonzero(lab[parent]==host);records=[];centres={name:[] for name in stages}
    bary=[]
    for i in range(8):
        for j in range(8-i):
            for offset in ([1/3,2/3] if i+j<7 else [1/3]):
                u=(i+offset)/8;v=(j+offset)/8;bary.append([1-u-v,u,v])
    bary=np.array(bary)
    for label in labels:
        ids=np.flatnonzero(lab[parent]==label);native_ids=np.flatnonzero(lab==label)
        # Same tessellated source locations in each stage; no resampling by UV.
        a=linear[ids];edge0=np.linalg.norm(a[:,[1,2,0]]-a,axis=2);row=dict(component=label,nativeFaces=native_ids.tolist(),stages={})
        weights=areas(a);weights/=weights.sum()
        for name,positions in stages.items():
            patch=positions[ids];centre=np.einsum('f,fj->j',weights,patch.mean(1));centres[name].append(centre)
            samples=np.einsum('bi,fij->fbj',bary,patch).reshape(-1,3);host_tri=positions[host_ids];dist,face,bc=closest_surface(samples,host_tri);closest=np.einsum('ni,nij->nj',bc,host_tri[face]);n=unit(np.cross(host_tri[:,1]-host_tri[:,0],host_tri[:,2]-host_tri[:,0]));signed=np.sum((samples-closest)*n[face],axis=1)
            edge=np.linalg.norm(patch[:,[1,2,0]]-patch,axis=2);change=100*(edge/edge0-1)
            row['stages'][name]=dict(centreMm=centre.tolist(),gapToClothMm=stats(dist),signedGapMm=stats(signed),edgeLengthChangePct=stats(change),areaRatio=float(areas(patch).sum()/areas(a).sum()),shape=shape(a.reshape(-1,3),patch.reshape(-1,3)))
        records.append(row)
    spacing={}
    for name,points in centres.items():
        points=np.array(points);spacing[name]=[dict(components=[labels[i],labels[j]],distanceMm=float(np.linalg.norm(points[i]-points[j]))) for i in range(len(points)) for j in range(i+1,len(points))]
    report=dict(scope='Geometry measurements of the diagnostic trial; incomplete source construction/support input. 64 evenly spaced interior samples per detail triangle; gap is Euclidean distance to main cloth component, not a normal-ray thickness.',hostComponent=host,details=records,centreSpacing=spacing)
    (out/'flower-measurements.json').write_text(json.dumps(report,indent=2)+'\n')
    render(root,model,source,recon,fit,labels,lab)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--model',required=True);p.add_argument('--labels',type=int,nargs='+',required=True);p.add_argument('--host',type=int,required=True);a=p.parse_args();run(a.root,a.model,a.labels,a.host)
