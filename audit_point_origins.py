"""Trace original grid-junction roles and check their current material addresses."""
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from transfer_landmarks import read_points
from surface_diagnostics import raster


def run():
    root=Path('..');out=Path('outputs/point-origin-audit');out.mkdir(exist_ok=True)
    export=root/'exports/Aetherform-ZWrap-inputs-20261119';audit=json.loads((export/'IntersectionAudit.json').read_text());provenance={r['pointName']:r for r in audit['pointProvenance']}
    original=np.load(root/'.work/flap-free-atlas-full-body-20261121/accepted-controls.npz');current=np.load('outputs/fitting-point-overlay-v1/paired-fitting-points.npz');names=list(current['names']);old_lookup={str(n):i for i,n in enumerate(original['names'])};assert len(names)==948
    assert set(names)==set(old_lookup) and set(names)<=set(provenance)
    topology=np.load(export/'ExportTopology.npz');original_replay=[]
    for prefix,key in [('source','source'),('original','original')]:
        pointfile=export/('Vanilla_DensityMatched.intersections.json' if prefix=='source' else 'AF_Small_MediumB.intersections.json')
        ns,faces,bary=read_points(pointfile);lookup={n:i for i,n in enumerate(ns)};ix=[lookup[n] for n in names]
        q=np.einsum('ni,nij->nj',bary[ix],topology[prefix+'_vertices'][topology[prefix+'_faces'][faces[ix]]])
        baseline=original[key][[old_lookup[n] for n in names]];error=float(np.linalg.norm(q-baseline,axis=1).max());assert error<1e-7;original_replay.append(error)
    vf=Path('outputs/bra-postprocess-v5');af=Path(json.loads(Path('af-fitting-mesh.json').read_text())['artifacts']['af-fitting-reference.npz']['path']).parent
    meshes=[np.load(vf/'body-fit-reference.npz'),np.load(af/'af-fitting-reference.npz')];points=[current['vanillaPosition'],current['afPosition']];point_paths=[vf/'Vanilla-BodyFit.points.json',af/'AF-Fitting.points.json']
    replay=[]
    for mesh,path,p in zip(meshes,point_paths,points):
        ns,face,bary=read_points(path);lookup={n:i for i,n in enumerate(ns)};ids=[lookup[n] for n in names]
        q=np.einsum('ni,nij->nj',bary[ids],mesh['position'][mesh['triangles'][face[ids]]]);replay.append(float(np.linalg.norm(q-p,axis=1).max()));assert replay[-1]<1e-6
    check_names=['Point003','Point004','Point008','Point043','Point083'];checks=[]
    for name in check_names:
        i=names.index(name);j=old_lookup[name];_,faces,bary=read_points(point_paths[1]);ii=list(read_points(point_paths[1])[0]).index(name);weights=bary[ii]@meshes[1]['weights'][faces[ii]]
        breast=sum(float(w) for b,w in zip(meshes[1]['boneNames'],weights) if str(b) in ['j_mune_l','j_mune_r'])
        checks.append(dict(name=name,role=provenance[name]['kind'],labels=provenance[name]['labels'],originalVanilla=original['source'][j].tolist(),currentVanilla=points[0][i].tolist(),vanillaDelta=(points[0][i]-original['source'][j]).tolist(),originalAf=original['original'][j].tolist(),currentAf=points[1][i].tolist(),afDelta=(points[1][i]-original['original'][j]).tolist(),afBreastWeight=breast))
    boundary=json.loads((root/'.work/breast-landmark-boundary-20261119/report.json').read_text());c=next(r for r in boundary['landmarks'] if r['side']=='right' and r['code']=='C')
    np.testing.assert_allclose(original['source'][old_lookup['Point004']],c['sourcePositionMm'],atol=1e-7)
    np.testing.assert_allclose(original['original'][old_lookup['Point004']],c['originalPositionMm'],atol=1e-7)
    row_names=[n for n in names if any('breast-' in label and 'row-0.75' in label for label in provenance[n]['labels'])]
    assert 'Point004' not in row_names and 'Point043' in row_names and 'Point083' in row_names
    row_ids=np.array([names.index(n) for n in row_names]);bounds=(-80,80,1210,1300);size=(900,700);scale=min(900/160,700/90)
    grid=np.load(root/'.work/continuous-landmark-breast-grid-20261119/grid.npz');old_pair=np.c_[original['source'],original['original']];construction=[]
    for side in ['left','right']:
        ids={}
        for rail in ['lower','upper']:
            pair=np.c_[grid['source_'+side+'_'+rail],grid['original_'+side+'_'+rail]]
            dist=np.linalg.norm(pair[:,None]-old_pair[None],axis=-1);best=dist.argmin(1);assert dist[np.arange(len(pair)),best].max()<.003
            ids[rail]=[names.index(str(original['names'][j])) for j in best]
        for model,p in zip(['vanilla','af'],points):
            low=float(p[ids['lower'],1].mean());high=float(p[ids['upper'],1].max());level=low+.75*(high-low)
            same_side=row_ids[p[row_ids,0]*(1 if side=='right' else -1)>0]
            construction.append(dict(side=side,model=model,currentBoundary75PercentHeightMm=level,centreHeightMm=float(p[names.index('Point004'),1]),centreMinusConstructionRowMm=float(p[names.index('Point004'),1]-level),inherited75PercentPointMaxHeightResidualMm=float(abs(p[same_side,1]-level).max())))
    def xy(p):return 450+p[0]*scale,350-(p[1]-1255)*scale
    im=Image.new('RGB',(1800,830),'#182129');draw=ImageDraw.Draw(im);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21)
    for col,(label,mesh,p) in enumerate(zip(['Current vanilla','Current AF'],meshes,points)):
        t=mesh['triangles'];v=mesh['position'];sel=(v[t][...,1].max(1)>1200)&(v[t][...,1].min(1)<1310)
        layer=raster(v[t[sel]],'front',bounds,size,vertex_normals=mesh['normal'][sel])[0];ld=ImageDraw.Draw(layer)
        for y in [1225,1250,1275,1300]:
            yy=xy([0,y,0])[1];ld.line([(0,yy),(900,yy)],fill='#54717b');ld.text((5,yy-23),str(y),font=font,fill='#d0dce0')
        for side in [-1,1]:
            ids=row_ids[(p[row_ids,0]*side>0)&(abs(p[row_ids,0])<80)&(p[row_ids,2]>60)];ids=ids[np.argsort(p[ids,0])]
            if len(ids)>1:ld.line([xy(q) for q in p[ids]],fill='#61d8ff',width=3)
            for i in ids:
                x,y=xy(p[i]);ld.ellipse((x-5,y-5,x+5,y+5),fill='#61d8ff')
        i=names.index('Point004');x,y=xy(p[i]);ld.ellipse((x-10,y-10,x+10,y+10),outline='#ffca70',width=3)
        ld.line([(x,y-12),(x+65,y-80)],fill='#ffca70',width=2);ld.text((x+65,y-105),'004 / boundary centre C',font=font,fill='#ffca70')
        im.paste(layer,(col*900,55));draw.text((col*900+18,12),label,font=font,fill='white')
    draw.text((20,772),'Cyan: inherited 75% row crossings (each side ends on the upper boundary). Orange: distinct C junction.',font=font,fill='white');draw.text((20,802),'The centre C is not part of the cyan horizontal construction row. Current positions unchanged.',font=font,fill='white');im.save(out/'original-point-roles-on-current-meshes.png')
    input_paths=[export/'IntersectionAudit.json',root/'.work/breast-landmark-boundary-20261119/report.json',root/'.work/continuous-landmark-breast-grid-20261119/report.json']
    report=dict(namedPairsTraced=len(names),originalExportReplayMaxErrorMm=original_replay,surfaceReplayMaxErrorMm=replay,centreDefinition=c,centreNotPartOf75PercentRow=True,currentConstructionRuleChecks=construction,originalToCurrentChecks=checks,allCurrentProvenance=[dict(name=n,**{k:v for k,v in provenance[n].items() if k!='pointName'}) for n in names],sourceHashes={p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in input_paths},geometryAndPointFilesChanged=False)
    (out/'point-origin-report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(namedPairsTraced=len(names),originalExportReplayMaxErrorMm=original_replay,surfaceReplayMaxErrorMm=replay,currentConstructionRuleChecks=construction),indent=2))


if __name__=='__main__':run()
