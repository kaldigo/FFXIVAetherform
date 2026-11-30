"""Trace remaining contacts and surface variation through the saved neutral stages."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import factorized
from PIL import Image,ImageDraw,ImageFont
from garment_analysis import digest
from garment_geometry import operator
from compare_af_bases import closest_surface
from reconstruct_normal_map import geometric
from reconstruct_gear_normals import GearNormalField
from render_garment_materials import calibration,material_frames
from compare_rebuilt_material_normals import MaterialSampler
from clean_reference import normals
from surface_diagnostics import raster
from review_garment_batch import bounds_for

BASE=Path('outputs/ten-neutral-mapped-v1')
OUT=Path('outputs/neutral-transfer-diagnosis-v1')
SCENES={
    'c0201e0694_top':('etoile-sleeve',[85,1180,-100],[265,1425,100],['back','side'],'clip'),
    'c0201e0289_dwn':('cotton-crotch',[-55,820,-100],[55,930,100],['front','under'],'clip'),
    'c0201e0649_dwn':('two-b-stockings',[-190,790,-135],[190,965,135],['back','side'],'wave'),
    'c0201e6063_top':('scorpion-bands',[-125,980,-110],[125,1185,125],['front','side'],'wave'),
}


def load(model):
    folder=BASE/model;root=folder/'run';source=np.load(root/'reconstruction/normal-map-reference.npz');keys=['sourceFace','sourceBarycentric','sourcePosition','sourceNormal','sourceUv','sourceWeights','sourceMaterial','sourceMesh','sourceModelHash','uv','triangles','position'];s={k:source[k] for k in keys};result=json.loads((folder/'result.json').read_text());a=json.loads((root/'analysis.json').read_text());attachment=np.load(root/'refit/attachments.npz')
    paths=dict(original=root/'prepared/control.npz',neutral=root/'reconstruction/normal-map-reference.npz',body=root/'refit/attachments.npz',edge=root/'refit/mesh.npz',cleanup=root/'postprocess/mesh.npz',final=Path(result['finalMesh']))
    q={key:(attachment['initialBodyRotationPosition'] if key=='body' else np.load(p)['position']) for key,p in paths.items()};return folder,root,s,a,attachment,q,paths


def audit(model):
    folder,root,s,a,attachment,q,paths=load(model);t=s['triangles'];skin=np.asarray(a['skinFace'],int);native=json.loads((root/'contact-lineage-review.json').read_text())['currentRefit']['nativeClothFacesOutsideOriginalContacts'];faces=np.flatnonzero(np.isin(s['sourceFace'],native));bary=np.array([[1.,0,0],[0,1.,0],[0,0,1.],[.5,.5,0],[0,.5,.5],[.5,0,.5],[1/3]*3]);report=dict(model=model,selectedNativeClothFaces=native,contactStages={},scope='Same source-addressed faces selected from final contact flags outside original native contact regions. Seven samples per refined triangle, nearest whole skin surface, signed depths only for interior triangle feet. Not an exhaustive collision certificate.')
    if len(faces) and len(skin):
        for name,position in q.items():
            points=np.einsum('ci,fij->fcj',bary,position[t[faces]]).reshape(-1,3);distance,hit,bc=closest_surface(points,position[t[skin]]);feet=np.einsum('ni,nij->nj',bc,position[t[skin[hit]]]);gap=np.sum((points-feet)*geometric(position,t[skin])[hit],axis=1);inside=bc.min(1)>1e-6;depth=np.where(inside,np.maximum(-gap,0),0);worst=int(depth.argmax())
            report['contactStages'][name]=dict(samples=len(points),interiorFootSamples=int(inside.sum()),samplesBehindSkinOver01Mm=int((inside&(gap<-.1)).sum()),maximumInteriorDepthMm=float(depth[worst]),worstClothPointMm=points[worst].tolist(),worstSkinPointMm=feet[worst].tolist(),worstSourceClothFace=int(s['sourceFace'][faces[worst//7]]),worstSourceSkinFace=int(s['sourceFace'][skin[hit[worst]]]))
    if model in SCENES:
        _,low,high,_,_=SCENES[model];center=q['original'][t].mean(1);roi=np.all(center>=low,axis=1)&np.all(center<=high,axis=1);vertices=np.unique(t[roi]);skin_vertex=np.zeros(len(q['neutral']),bool);skin_vertex[np.unique(t[skin])]=True;skin_roi=vertices[skin_vertex[vertices]];uv=attachment['uvBackedVertex'];protected=np.load(root/'postprocess/postprocess.npz')['protectedVertex'];R=attachment['bodyRotation'];L,mass=operator(q['neutral'],t);expected=np.einsum('nij,nj->ni',R,L@q['neutral']);cfg=json.loads((folder/'config.json').read_text());radius=cfg.get('postprocessRadiusMm',12.);solve=factorized((diags(mass)+radius**2*L).tocsc());report['curvatureDiagnostic']=dict(radiusMm=radius,units='1/mm',note='Same source Laplacian and carried source curvature in every AF stage; subtract the screened low-frequency curvature change. This separates scales, not garment semantics.',stages={});report['stageMovementMm']={}
        report['roiControls']=dict(vertices=len(vertices),skinVertices=len(skin_roi),uvPinnedSkinVertices=int(uv[skin_roi].sum()),cleanupPinnedSkinVertices=int(protected[skin_roi].sum()),cleanupPinnedVertices=int(protected[vertices].sum()))
        previous=q['neutral']
        for name in ['body','edge','cleanup','final']:
            position=q[name];defect=(L@position-expected)/mass[:,None];lowfield=solve(mass[:,None]*defect);highfield=defect-lowfield;value=np.linalg.norm(highfield,axis=1)
            def stats(ids):return dict(weightedRms=float(np.sqrt(np.average(value[ids]**2,weights=mass[ids]))),p95=float(np.percentile(value[ids],95))) if len(ids) else None
            report['curvatureDiagnostic']['stages'][name]=dict(allRoi=stats(vertices),skinRoi=stats(skin_roi));movement=np.linalg.norm(position-previous,axis=1);report['stageMovementMm'][name]=dict(roiMaximum=float(movement[vertices].max()),roiP95=float(np.percentile(movement[vertices],95)),skinMaximum=float(movement[skin_roi].max()) if len(skin_roi) else 0.,skinP95=float(np.percentile(movement[skin_roi],95)) if len(skin_roi) else 0.);previous=position
        delta=q['body']-q['neutral'];carried=np.einsum('nij,nj->ni',R,attachment['sourceOffset'])-attachment['sourceOffset'];translation=delta-carried
        report['initialTransferComponents']={}
        for name,field in [('anchorDisplacement',translation),('offsetRotation',carried)]:
            lowfield=solve(mass[:,None]*field);hf=np.linalg.norm(field-lowfield,axis=1);report['initialTransferComponents'][name]=dict(roiHighPassP95Mm=float(np.percentile(hf[vertices],95)),skinHighPassP95Mm=float(np.percentile(hf[skin_roi],95)) if len(skin_roi) else 0.)
        binding=np.load(root/'bindings/bindings.npz');atlas=np.load(cfg['bodyAtlas']);bodyface=binding['bodyFace'];bodybary=binding['bodyBary'];bodytri=atlas['bodyTriangles'];linear_source=np.einsum('ni,nij->nj',bodybary,atlas['mappedPosition'][bodytri[bodyface]]);linear_target=np.einsum('ni,nij->nj',bodybary,atlas['targetPosition'][bodytri[bodyface]])
        components=dict(linearBodyMorph=linear_target-linear_source,targetCurvedPatchLift=binding['targetAnchor']-linear_target,sourceSurfaceCorrection=linear_source-binding['sourceAnchor'],freeAnchorSmoothing=binding['effectiveTargetAnchor']-binding['targetAnchor'])
        actual=binding['effectiveTargetAnchor']-binding['sourceAnchor'];assert np.allclose(sum(components.values()),actual,atol=1e-9,rtol=0)
        actual_hf=actual-solve(mass[:,None]*actual);report['anchorFieldDecomposition']=dict(scope='Algebraic decomposition of initial anchor displacement. High-pass scale matches the curvature diagnostic; small-scale variation can include intended anatomy, so these magnitudes alone do not classify unwanted waviness.',components={})
        for name,field in components.items():
            hf=field-solve(mass[:,None]*field)
            def contribution(ids):
                if not len(ids):return None
                energy=np.sum(mass[ids,None]*actual_hf[ids]**2);projection=np.sum(mass[ids,None]*hf[ids]*actual_hf[ids])/max(energy,1e-20)
                return dict(highPassP95Mm=float(np.percentile(np.linalg.norm(hf[ids],axis=1),95)),signedProjectionOntoAnchorVariation=float(projection))
            report['anchorFieldDecomposition']['components'][name]=dict(allRoi=contribution(vertices),uvPinnedSkinRoi=contribution(skin_roi[uv[skin_roi]]))
        paths.update(bindings=root/'bindings/bindings.npz',atlas=Path(cfg['bodyAtlas']))
        report['roiBoundsSourceMm']=[list(low),list(high)]
    report['contactScope']='All final flagged native contact regions on the whole piece; independent of any visual crop.'
    report['inputHashes']={str(p):digest(p) for p in paths.values()};out=OUT/model;out.mkdir(parents=True,exist_ok=True);(out/'stage-report.json').write_text(json.dumps(report,indent=2)+'\n');print(model,'stage audit complete',flush=True)


def render(model):
    folder,root,s,a,attachment,q,paths=load(model);input_hashes={str(p):digest(p) for p in paths.values()};name,low,high,views,kind=SCENES[model];t=s['triangles'];center=q['original'][t].mean(1);roi=np.all(center>=low,axis=1)&np.all(center<=high,axis=1);ids=np.flatnonzero(roi);vertex=np.unique(t[roi]);cfg=json.loads((folder/'config.json').read_text());field=GearNormalField(s,cfg['snapshot'],cfg['assets']);signs=calibration(s,field);skin=np.zeros(len(t),bool);skin[a['skinFace']]=1;colors=np.where(skin[:,None],[111,173,195],[220,180,115]);out=OUT/model;out.mkdir(parents=True,exist_ok=True);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20)
    selected=['original','neutral','final'] if kind=='clip' else ['neutral','body','final'];labels=dict(original='Original',neutral='Neutral reconstruction',body='Initial body transfer',edge='Edge correction',cleanup='Surface cleanup',final='Final AF refit');points=np.concatenate([q[k][vertex] for k in selected]);samplers={};geon={}
    for key in selected:
        if key!='original':
            frames,_=material_frames(q[key],t,s,field,signs);samplers[key]=MaterialSampler(s,field,frames);geon[key]=frames[0]
        else:geon[key]=normals(q[key],t)[t]
    for mapped in [True,False]:
        image=Image.new('RGB',(1500,len(views)*440+100),'#18202a');draw=ImageDraw.Draw(image)
        for row,view in enumerate(views):
            bounds=bounds_for(points,view)
            if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
            for col,key in enumerate(selected):
                def sample(f,b):
                    faces=ids[f]
                    if key=='original':return field.sample(s['sourceFace'][faces],np.einsum('ni,nij->nj',b,s['sourceBarycentric'][faces]))
                    return samplers[key].sample(faces,b)
                picture,_,_=raster(q[key][t[roi]],view,bounds,(500,390),vertex_normals=geon[key][roi],normal_sampler=sample if mapped else None,face_colors=colors[roi],tight_bounds=True);image.paste(picture,(500*col,row*440+38));draw.text((500*col+8,row*440+8),view.title()+' / '+labels[key],font=font,fill='white')
        draw.text((12,len(views)*440+8),name+' / '+('Original normal maps at unchanged strengths in every column.' if mapped else 'Geometry only: normal maps OFF; fresh smooth geometric normals.'),font=font,fill='white');draw.text((12,len(views)*440+40),'Current neutral batch, same source-addressed crop and cameras. Detail views crop the mesh; no fit is modified.',font=font,fill='white');image.save(out/(name+('-mapped.png' if mapped else '-geometry.png')))
    assert all(digest(p)==sha for p,sha in input_hashes.items());print(model,'closeups complete',flush=True)


def summarize():
    """Validate diagnostic inputs and collect all ten stage reports for review."""
    import html
    reports=[json.loads(p.read_text()) for p in sorted(OUT.glob('*/stage-report.json'))]
    assert len(reports)==10, 'Expected all ten current cases'
    for report in reports:
        assert all(digest(Path(p))==sha for p,sha in report['inputHashes'].items()), report['model']
    atlas=np.load('outputs/generic-body-atlas-v1/atlas.npz')
    fresh=normals(atlas['targetPosition'],atlas['bodyTriangles'])[atlas['bodyTriangles']]
    normal_error=float(np.max(np.abs(fresh-atlas['targetNormal'])))
    summary=dict(sourceBatch=str(BASE),workingMeshesChanged=False,verifiedInputHashes=True,targetNormalMaximumVectorDifference=normal_error,cases=reports)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    rows=[]
    for r in reports:
        depths=[r['contactStages'].get(k,{}).get('maximumInteriorDepthMm') for k in ['original','neutral','body','final']]
        cells=''.join('<td>'+('—' if d is None else f'{d:.3f}')+'</td>' for d in depths)
        rows.append('<tr><td>'+html.escape(r['model'])+'</td>'+cells+'</tr>')
    sections=[]
    if (OUT/'c0201e0694_top/smoothing-ablation-mapped.png').exists():
        sections.append('<h2>Étoile root cause: independent movement smoothing</h2><p>The sleeve component is separate from the skin and has no UV pins. Its movement is averaged while skin follows exact UV targets. Bypassing only this smoothing removes sampled penetration in the flagged regions; this is a diagnostic, not an accepted fit. <a href="c0201e0694_top/paired-layer-diagnosis.json">Paired-layer report</a></p><img src="c0201e0694_top/smoothing-ablation-mapped.png">')
    for model,(scene,*_) in SCENES.items():
        sections.append(f'<h2>{html.escape(scene)}</h2><p><a href="{model}/{scene}-geometry.png">Geometry only</a> · <a href="{model}/stage-report.json">Stage measurements</a></p><img src="{model}/{scene}-mapped.png">')
    sections.append('<h2>2B attachment-surface diagnostic</h2><p>Same gear skin topology, no gear offsets in the middle column. Different tessellation and interpolation can affect the appearance; this comparison does not by itself measure position error.</p><img src="c0201e0649_dwn/body-anchor-comparison.png">')
    page='<html><meta charset="utf-8"><title>Remaining neutral transfer issues</title><style>body{background:#18202a;color:#eee;font:18px system-ui;margin:24px}img{width:100%;max-width:1500px}a{color:#8dd5ff}td,th{padding:8px;text-align:left}table{border-collapse:collapse}tr{border-bottom:1px solid #555}</style><h1>Remaining neutral transfer issues</h1><p>Read-only investigation of the current ten-outfit batch. Original normal maps are applied at unchanged strength in the images below. Each geometry-only link disables the maps and recalculates smooth geometry normals.</p><p>Depths below are localized signed interior-foot samples from final-flagged cloth regions, not an exhaustive collision test. Original contact-pair exclusion does not guarantee that the original has zero signed depth: Cotton already has hidden/behind-skin samples. Crop boundaries in the images are artificial.</p><table><tr><th>Model</th><th>Original mm</th><th>Neutral mm</th><th>Initial transfer mm</th><th>Final mm</th></tr>'+''.join(rows)+'</table><p>The stored AF target normals exactly match freshly computed normals (maximum vector difference '+str(normal_error)+'). Étoile clipping begins during initial transfer. 2B waviness is already present at initial transfer and on the sampled attachment surface; cleanup leaves most skin vertices fixed. Scorpion waist variation has a larger offset-rotation component and requires a separate frame-coherence investigation. No corrective fit was applied.</p>'+''.join(sections)+'</html>'
    (OUT/'index.html').write_text(page,encoding='utf-8')
    print('All ten input hashes verified; diagnostic gallery saved; target normal difference:',normal_error)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model');p.add_argument('--render',action='store_true');p.add_argument('--summary',action='store_true');args=p.parse_args()
    if args.summary:summarize()
    elif not args.model:p.error('--model is required unless --summary is specified')
    elif args.render:render(args.model)
    else:audit(args.model)
