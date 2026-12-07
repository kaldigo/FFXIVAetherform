"""Render actual exported static meshes, preserving visibility and source lineage."""
from pathlib import Path
import sys,json,os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parents[2];out=root.parent/'af-static-release-validation-20261207'
manifest_path=Path(sys.argv[1]) if len(sys.argv)>1 else out/'reduced-set.json'
manifest=json.loads(manifest_path.read_text())
engine=Path(manifest['cases'][0]['package'])/'engine';sys.path[:0]=[str(engine),str(engine/'solver-libraries')]
from surface_diagnostics import raster
from reference_surface import load_snapshot,mesh_arrays
from native_variant_contacts import read_context
font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',16)
rows=manifest['cases'];results=[]
review=out/('review-final' if len(sys.argv)>1 else 'review');review.mkdir(exist_ok=True)
for spec in rows:
    folder=Path(spec['output']);report=folder/'report.json'
    if not report.is_file() or json.loads(report.read_text())['status']!='native-export-passed':
        folder=folder.with_name(folder.name+'-cachecheck2');report=folder/'report.json'
    if not report.is_file():continue
    data=json.loads(report.read_text());case=Path(data['geometryCase'])
    if data['status']!='native-export-passed':continue
    m=dict(np.load(case/'native-mesh.npz'));high=dict(np.load(case/'geometry/source.npz'))
    cfg=json.loads((case/'config.json').read_text());coexist,_=read_context(cfg['snapshot'],cfg.get('nativeVisibilityStates',[]))
    sub=high['sourceSubmesh'][high['sourceFace']];visible=np.ones(len(sub),bool)
    known=(sub>=0)&(sub<len(coexist));visible[known]&=np.diag(coexist)[sub[known]]
    # Read the emitted MDL; use the writer's independently verified source schedule.
    ns,raw,meshes=load_snapshot(data['nativeSnapshot']);original=load_snapshot(cfg['snapshot'])[2];original={x['id']:x for x in original}
    p=np.zeros((len(m['triangles']),3,3));n=p.copy()
    part=high['sourceMesh'][high['sourceFace']];shaped=~(high['sourceShapeFace'][high['sourceFace']]<0)
    for mesh in meshes:
        mid=mesh['id'];ids=np.flatnonzero(part==mid);src=original[mid]
        domains=list(range(src['subMeshStart'],src['subMeshStart']+src['subMeshCount'])) if src['subMeshCount'] else [-1]
        order=np.concatenate([np.r_[ids[(sub[ids]==d)&shaped[ids]],ids[(sub[ids]==d)&~shaped[ids]]] for d in sorted(domains,key=lambda d:(0 if np.any(shaped[ids]&(sub[ids]==d)) else 1,int(np.sum(~shaped[ids]&(sub[ids]==d)))))])
        pp,nn,_,_=mesh_arrays(ns,raw,mesh,ns['tables']['Bones']);p[order]=pp;n[order]=nn
    p=p[visible];n=n[visible]
    skin=np.array(['b0001' in str(high['sourceMaterialName'][f]).lower() for f in high['sourceFace']])[visible]
    colors=np.where(skin[:,None],[110,172,194],[218,186,124]);bounds3=(p.min((0,1)),p.max((0,1)))
    sheet=Image.new('RGB',(900,440),'#18202a');draw=ImageDraw.Draw(sheet)
    for i,view in enumerate(['front','back','side']):
        lo,hi=bounds3;axis=2 if view=='side' else 0;mid=(lo[axis]+hi[axis])/2
        width=max(hi[axis]-lo[axis],(hi[1]-lo[1])*.70)*1.08
        bounds=(mid-width/2,mid+width/2,lo[1]-15,hi[1]+15)
        image,_,_=raster(p,view,bounds,(300,390),vertex_normals=n,face_colors=colors,tight_bounds=True)
        sheet.paste(image,(i*300,25));draw.text((i*300+5,4),spec['tag'].removesuffix('-v1')+' / '+view,font=font,fill='white')
    draw.text((5,419),'Actual exported MDL. Geometry normals; texture normal maps omitted. Default visible shape.',font=font,fill='white')
    path=review;sheet.save(path/(spec['tag']+'.png'))
    results.append(dict(key=spec['key'],image=str(path/(spec['tag']+'.png')),nativeSha256=data['nativeSha256']))
    print(spec['tag'],flush=True)
(review/'index.json').write_text(json.dumps(results,indent=2))
