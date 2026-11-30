"""Replay a saved outfit through constrained transfer, retaining old outputs."""
import argparse,json,shutil,time
from pathlib import Path
import numpy as np
import garment_pipeline as stages
from garment_analysis import digest
from garment_deformation import run as deform
from review_garment_batch import proposed_correction,bounds_for
from render_garment_materials import render_case,calibration,material_frames
from reconstruct_gear_normals import GearNormalField
from compare_rebuilt_material_normals import MaterialSampler
from surface_diagnostics import raster
from clean_reference import normals
from garment_geometry import operator
from reconstruction_layers import gaps
from garment_transfer_clearance import unpack


def run(model,output):
    base=Path('outputs/ten-neutral-mapped-v1')/model;old=base/'run';folder=Path(output)
    if folder.exists():raise ValueError('Use a new output directory')
    root=folder/'run';root.mkdir(parents=True)
    inputs=[old/'analysis.json',old/'reconstruction/normal-map-reference.npz',old/'bindings/bindings.npz',old/'refit/attachments.npz',Path(json.loads((base/'result.json').read_text())['finalMesh'])]
    hashes={str(p):digest(p) for p in inputs};cfg=json.loads((base/'config.json').read_text());cfg['output']=str(root)
    (folder/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    for name in ['prepared','reconstruction','bindings']:
        (root/name).mkdir()
        files={'prepared':['source-reference.npz','control.npz'],'reconstruction':['normal-map-reference.npz'],'bindings':['bindings.npz']}[name]
        for file in files:shutil.copy2(old/name/file,root/name/file)
    shutil.copy2(old/'analysis.json',root/'analysis.json')
    code=folder/'code';code.mkdir()
    for file in ['garment_transfer_clearance.py','garment_pipeline.py','garment_deformation.py','review_transfer_clearance.py']:shutil.copy2(file,code/file)
    ref=root/'reconstruction/normal-map-reference.npz';analysis=root/'analysis.json';binding=root/'bindings/bindings.npz'
    tick=time.perf_counter();guard=stages.safe_correction
    try:
        stages.safe_correction=proposed_correction
        stages.refit(ref,binding,analysis,root/'refit',binding)
        print('constrained refit complete',time.perf_counter()-tick,flush=True)
        stages.postprocess(root/'refit/mesh.npz',ref,root/'refit/attachments.npz',analysis,root/'postprocess',cfg.get('postprocessRadiusMm',12.),cfg.get('postprocessFidelityMm',5.),cfg.get('postprocessMaximumMovementMm',2.))
        final=root/'postprocess/mesh.npz'
        if cfg.get('constructionAnalysis'):
            deform(ref,final,root/'refit/attachments.npz',analysis,cfg['constructionAnalysis'],root/'deformation');final=root/'deformation/mesh.npz'
    finally:stages.safe_correction=guard
    case=dict(model=model,name='Étoile Longcoat',folder=str(folder),config=str(folder/'config.json'),finalMesh=str(final))
    s=np.load(ref);new=np.load(final);previous=np.load(inputs[-1]);a=json.loads(analysis.read_text());t=s['triangles'];attachment=np.load(root/'refit/attachments.npz');w,_,_=unpack(attachment)
    report=dict(inputHashes=hashes,codeHashes={p.name:digest(p) for p in code.iterdir()},finalMesh=str(final),seconds=time.perf_counter()-tick,geometryAccepted=False,scope='Same saved reconstruction, body binding, analysis and support policy; fresh constrained refit, cleanup and support routing. Same explicit shape-preview policy as baseline; production guards are unchanged.')
    report['payloadUnchanged']={k:np.array_equal(new[k],previous[k]) for k in ['triangles','weights','boneNames','sourceFace','sourceBarycentric','uv']}
    fixed=attachment['uvBackedVertex'];skinvertices=np.unique(t[np.asarray(a['skinFace'],int)])
    report['maximumUvAttachmentChangeMm']=float(np.linalg.norm(new['position'][fixed]-previous['position'][fixed],axis=1).max())
    report['maximumSkinChangeMm']=float(np.linalg.norm(new['position'][skinvertices]-previous['position'][skinvertices],axis=1).max())
    report['finalClearanceDeficitMm']=float(max(0,(w['sourceGapMm']-gaps(new['position'],t,w)).max()))
    report['contacts']=contacts(model,s,a,previous['position'],new['position'])
    audit_geometry(folder,old,s,a,previous['position'],new['position'],attachment)
    render_case(case);render_closeup(folder,s,a,cfg,previous['position'],new['position'],attachment)
    assert all(digest(Path(p))==sha for p,sha in hashes.items())
    report['oldInputsHashVerifiedUnchanged']=True
    (folder/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    (folder/'index.html').write_text('<meta charset="utf-8"><title>Constrained transfer</title><style>body{background:#18202a;color:white;font:18px system-ui}img{width:100%}a{color:skyblue}</style><h1>Étoile constrained transfer</h1><p>Saved analysis, reconstruction and bindings reused unchanged. Shape-preview constraints remain incomplete; see measurements.</p><a href="result.json">Measurements</a><img src="sleeve-mapped.png"><img src="sleeve-geometry.png"><img src="shape-comparison.png">',encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


def contacts(model,s,a,previous,current):
    from compare_af_bases import closest_surface
    from reconstruct_normal_map import geometric
    prior=json.loads((Path('outputs/neutral-transfer-diagnosis-v1')/model/'stage-report.json').read_text());t=s['triangles'];skin=np.asarray(a['skinFace'],int)
    faces=np.flatnonzero(np.isin(s['sourceFace'],prior['selectedNativeClothFaces']));bc=np.array([[1.,0,0],[0,1.,0],[0,0,1.],[.5,.5,0],[0,.5,.5],[.5,0,.5],[1/3]*3]);result={}
    for name,v in [('previous',previous),('constrained',current)]:
        points=np.einsum('ci,fij->fcj',bc,v[t[faces]]).reshape(-1,3);_,hit,b=closest_surface(points,v[t[skin]]);feet=np.einsum('ni,nij->nj',b,v[t[skin[hit]]]);gap=np.sum((points-feet)*geometric(v,t[skin])[hit],axis=1);depth=np.where(b.min(1)>1e-6,np.maximum(-gap,0),0)
        result[name]=dict(maximumInteriorDepthMm=float(depth.max()),samplesBehindOver01Mm=int((depth>.1).sum()),samples=len(depth))
    return result


def audit_geometry(folder,old,s,a,previous,current,attachment):
    from review_current_outfits import contacts as crossing_contacts
    from scipy.sparse import diags
    t=s['triangles'];skin=np.zeros(len(t),bool);skin[a['skinFace']]=True
    pairs=crossing_contacts(current,t,skin);baseline=np.load(old/'failure-locations.npz')
    native=lambda pairs:set(map(tuple,s['sourceFace'][pairs].tolist()))
    original=native(baseline['originalPairs']);before=native(baseline['currentRefitPairs']);after=native(pairs)
    cloth=lambda pairs:sorted({x[1] for x in pairs-original})
    cross=lambda p:np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
    b=np.load(folder/'run/bindings/bindings.npz');p=s['position'];raw=b['targetAnchor']+np.einsum('nij,nj->ni',b['bodyRotation'],p-b['sourceAnchor'])
    initial=attachment['initialBodyRotationPosition'];L,mass=operator(p,t);Q=diags(mass)+18**2*L;energy={}
    for name,v in [('unsmoothed',raw),('constrainedInitial',attachment['constrainedBodyRotationPosition'])]:
        d=v-initial;energy[name]=float(np.sum(d*(Q@d)))
    report=dict(previousNativeClothContactFacesOutsideOriginal=cloth(before),newNativeClothContactFacesOutsideOriginal=cloth(after),newNativePairCountOutsideOriginal=len(after-original),previousNativePairCountOutsideOriginal=len(before-original),finalRefinedContactPairs=len(pairs),newReversedTrianglesAgainstPrevious=int((np.sum(cross(current)*cross(previous),axis=1)<=0).sum()),smoothingEnergyOfInitialCorrection=energy,scope='Exact triangle-crossing review includes touching/coplanar contacts; original native contact pairs are excluded. Not a global self-collision certificate.')
    (folder/'geometry-audit.json').write_text(json.dumps(report,indent=2)+'\n');np.savez_compressed(folder/'final-contact-pairs.npz',pairs=pairs)


def render_closeup(folder,s,a,cfg,previous,current,attachment):
    from PIL import Image,ImageDraw,ImageFont
    t=s['triangles'];p=s['position'];center=p[t].mean(1);roi=np.all(center>=[85,1180,-100],axis=1)&np.all(center<=[265,1425,100],axis=1);ids=np.flatnonzero(roi)
    b=np.load(folder/'run/bindings/bindings.npz');raw=b['targetAnchor']+np.einsum('nij,nj->ni',b['bodyRotation'],p-b['sourceAnchor'])
    variants=[previous,raw,current];titles=['Previous / smoothed','Diagnostic / unsmoothed','New / constrained smoothing'];points=np.concatenate([v[np.unique(t[roi])] for v in variants]);field=GearNormalField(s,cfg['snapshot'],cfg['assets']);signs=calibration(s,field)
    skin=np.zeros(len(t),bool);skin[a['skinFace']]=True;colors=np.where(skin[:,None],[111,173,195],[220,180,115]);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19)
    frames=[material_frames(v,t,s,field,signs)[0] for v in variants];samplers=[MaterialSampler(s,field,f) for f in frames]
    for mapped in [True,False]:
        image=Image.new('RGB',(1500,980),'#18202a');draw=ImageDraw.Draw(image)
        for row,view in enumerate(['back','side']):
            bounds=bounds_for(points,view)
            if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
            for col,v in enumerate(variants):
                def sample(f,bary):return samplers[col].sample(ids[f],bary)
                picture,_,_=raster(v[t[roi]],view,bounds,(500,390),vertex_normals=frames[col][0][roi] if mapped else normals(v,t)[t[roi]],normal_sampler=sample if mapped else None,face_colors=colors[roi],tight_bounds=True);image.paste(picture,(500*col,row*440+38));draw.text((500*col+8,row*440+8),view.title()+' / '+titles[col],font=font,fill='white')
        draw.text((12,888),'Original normal maps at unchanged strength.' if mapped else 'Normal maps OFF; freshly computed geometry normals.',font=font,fill='white')
        draw.text((12,920),'Left/right: full refits with cleanup and support routing. Middle: unsmoothed initial-transfer diagnostic.',font=font,fill='white')
        image.save(folder/('sleeve-mapped.png' if mapped else 'sleeve-geometry.png'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--model',default='c0201e0694_top');parser.add_argument('--output',required=True);args=parser.parse_args();run(args.model,args.output)
