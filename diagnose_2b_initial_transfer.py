"""Read-only anchor/offset-rotation ablations of original saved 2B transfer."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from garment_analysis import digest
from garment_pipeline import export,read_analysis
from reference_surface import unit
from clean_reference import normals
from reconstruct_gear_normals import GearNormalField
from render_garment_materials import calibration,material_frames
from compare_rebuilt_material_normals import MaterialSampler
from review_garment_batch import bounds_for
from surface_diagnostics import raster


def split_transfer(position,binding):
    p=np.asarray(position);a=binding['sourceAnchor'];target=binding['effectiveTargetAnchor']
    offset=p-a;carried=np.einsum('nij,nj->ni',binding['bodyRotation'],offset)
    anchor=target-a;rotation=carried-offset
    variants=dict(source=p.copy(),anchorOnly=p+anchor,rotationOnly=p+rotation,combined=target+carried)
    fields=dict(anchorMovement=anchor,rotationMovement=rotation,sourceOffset=offset,transportedOffset=carried,
                anchorSmoothing=target-binding['targetAnchor'],uvBackedVertex=binding['uvBackedVertex'])
    return variants,fields


def edge_pairs(t,face_mask):
    adjacency={}
    for f in np.flatnonzero(face_mask):
        for i,j in [(0,1),(1,2),(2,0)]:adjacency.setdefault(tuple(sorted(t[f,[i,j]])),[]).append(int(f))
    return np.array([e for e,f in adjacency.items() if len(f)==2]),np.array([f for e,f in adjacency.items() if len(f)==2])


def geometric_face_normals(p,t):
    return unit(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]))


def render(folder,s,analysis,cfg,variants):
    t=s['triangles'];center=s['position'][t].mean(1)
    # Diagnostic crop only; decomposition has no garment/anatomical selections.
    roi=(center[:,1]>790)&(center[:,1]<965)&(abs(center[:,0])<190)&(abs(center[:,2])<135)
    zoom=(center[:,1]>820)&(center[:,1]<885)&(abs(center[:,0])<60)&(center[:,2]<-20)
    skin=np.zeros(len(t),bool);skin[analysis['skinFace']]=True;colors=np.where(skin[:,None],[111,173,195],[220,180,115])
    keys=['source','anchorOnly','rotationOnly','combined'];titles=['Source reconstruction','Anchor movement only','Rotation only / source anchors','Combined / saved initial']
    field=GearNormalField(s,cfg['snapshot'],cfg['assets']);signs=calibration(s,field)
    geon={k:normals(variants[k],t)[t] for k in keys}
    samplers={k:MaterialSampler(s,field,material_frames(variants[k],t,s,field,signs)[0]) for k in keys}
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19)
    for mask,views,prefix in [(roi,['front','back','side'],'comparison'),(zoom,['back'],'marked-area')]:
        faceids=np.flatnonzero(mask);points=np.concatenate([variants[k][np.unique(t[mask])] for k in keys])
        for mapped in [True,False]:
            image=Image.new('RGB',(2000,440*len(views)+120),'#18202a');draw=ImageDraw.Draw(image)
            for row,view in enumerate(views):
                bounds=bounds_for(points,view)
                if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
                for col,key in enumerate(keys):
                    def sample(f,bary):return samplers[key].sample(faceids[f],bary)
                    layer,_,_=raster(variants[key][t[mask]],view,bounds,(500,390),vertex_normals=geon[key][mask],normal_sampler=sample if mapped else None,face_colors=colors[mask],tight_bounds=True)
                    image.paste(layer,(500*col,440*row+38));draw.text((500*col+8,440*row+8),view.title()+' / '+titles[col],font=font,fill='white')
            y=440*len(views)
            draw.text((12,y+8),'Original normal maps ON, unchanged strengths and source UV sampling.' if mapped else 'Normal maps OFF; freshly recalculated geometric smooth normals.',font=font,fill='white')
            draw.text((12,y+42),'Rotation-only retains source anchors: a contribution diagnostic, not an AF fit. Same cameras, crop and lights.',font=font,fill='white')
            draw.text((12,y+76),'Combined reproduces saved initial transfer. No clearance, curve fitting or cleanup applied. Existing meshes unchanged.',font=font,fill='white')
            image.save(folder/(prefix+('-mapped.png' if mapped else '-geometry.png')))
    # Compact main comparison omits the source-space rotation-only ablation.
    for mapped in [True,False]:
        suffix='mapped' if mapped else 'geometry';full=Image.open(folder/f'comparison-{suffix}.png');pair=Image.new('RGB',(1500,full.height),'#18202a')
        for dst,src in enumerate([0,1,3]):pair.paste(full.crop((src*500,0,src*500+500,1320)),(dst*500,0))
        draw=ImageDraw.Draw(pair);draw.text((12,1328),'Original normal maps ON.' if mapped else 'Normal maps OFF; geometric smooth normals.',font=font,fill='white')
        draw.text((12,1362),'Source / anchor movement with unrotated offsets / combined initial transfer.',font=font,fill='white')
        draw.text((12,1396),'Cause-isolation diagnostics; existing meshes and bindings unchanged.',font=font,fill='white');pair.save(folder/f'anchor-vs-combined-{suffix}.png')


def run(output):
    folder=Path(output)
    if folder.exists():raise ValueError('Use a fresh diagnostic folder')
    folder.mkdir();base=Path('outputs/ten-neutral-mapped-v1/c0201e0649_dwn');root=base/'run'
    paths=[root/'reconstruction/normal-map-reference.npz',root/'bindings/bindings.npz',root/'refit/attachments.npz',root/'analysis.json',root/'deformation/mesh.npz',base/'config.json']
    hashes={str(p):digest(p) for p in paths};s=np.load(paths[0]);b=np.load(paths[1]);attachment=np.load(paths[2]);analysis=read_analysis(paths[3]);cfg=json.loads(paths[5].read_text())
    p=s['position'];t=s['triangles'];variants,fields=split_transfer(p,b)
    saved_error=np.linalg.norm(variants['combined']-attachment['initialBodyRotationPosition'],axis=1)
    assert saved_error.max()<1e-9
    fields['combinedMinusSource']=variants['combined']-p
    np.savez_compressed(folder/'contributions.npz',**fields)
    code=folder/'code';code.mkdir()
    for name in ['diagnose_2b_initial_transfer.py','garment_binding.py','garment_pipeline.py','render_garment_materials.py','compare_rebuilt_material_normals.py','reconstruct_gear_normals.py','surface_diagnostics.py']:shutil.copy2(name,code/name)
    skin=np.zeros(len(t),bool);skin[analysis['skinFace']]=True;edges,pairs=edge_pairs(t,skin)
    marked=np.array([1713,1927]);vertex=np.unique(t[marked]);centre=p[t[marked]].mean((0,1));region=np.linalg.norm(p[edges].mean(1)-centre,axis=1)<25
    localpairs=pairs[region];localvertices=np.unique(t[localpairs]);normal=normals(p,t)
    measurements={}
    for key,v in variants.items():
        n=geometric_face_normals(v,t);angle=lambda fs:np.degrees(np.arccos(np.clip(np.sum(n[fs[:,0]]*n[fs[:,1]],axis=1),-1,1)))
        local=angle(localpairs);allskin=angle(pairs)
        measurements[key]=dict(markedEdgeTurnDegrees=float(angle(marked[None])[0]),localEdges=len(localpairs),localP95TurnDegrees=float(np.percentile(local,95)),
                               localMaximumTurnDegrees=float(local.max()),skinP95TurnDegrees=float(np.percentile(allskin,95)),
                               maximumMovementFromSourceMm=float(np.linalg.norm(v-p,axis=1).max()))
        mesh={k:s[k] for k in ['triangles','uv','weights','boneNames','group','sourceFace','sourceBarycentric']};mesh['position']=v;export(folder/key,mesh)
    raw=b['targetAnchor']+fields['transportedOffset'];n=geometric_face_normals(raw,t);rawturn=float(np.degrees(np.arccos(np.clip(n[marked[0]]@n[marked[1]],-1,1))))
    pervertex={str(i):dict(uvBacked=bool(b['uvBackedVertex'][i]),sourcePosition=p[i].tolist(),sourceOffset=fields['sourceOffset'][i].tolist(),
                          sourceOffsetLengthMm=float(np.linalg.norm(fields['sourceOffset'][i])),anchorMovement=fields['anchorMovement'][i].tolist(),
                          rotationMovement=fields['rotationMovement'][i].tolist(),anchorSmoothing=fields['anchorSmoothing'][i].tolist(),
                          anchorSmoothingLengthMm=float(np.linalg.norm(fields['anchorSmoothing'][i])),
                          sourceNormalAnchorMovementMm=float(fields['anchorMovement'][i]@normal[i]),sourceNormalRotationMovementMm=float(fields['rotationMovement'][i]@normal[i])) for i in vertex}
    report=dict(scope='Original saved neutral 2B reconstruction/binding; isolate initial transfer only. No new fit or smoothing. Source UVs retained in diagnostic exports and material rendering.',
                formula='offset=p-sourceAnchor; anchorDelta=effectiveTargetAnchor-sourceAnchor; rotationDelta=R*offset-offset; combined=p+anchorDelta+rotationDelta',
                ablationCaveat='Rotation-only uses original source anchors and is not target-shaped. Geometric angles are nonlinear and cannot be added as contribution percentages.',
                savedInitialMaximumReproductionErrorMm=float(saved_error.max()),variants=measurements,markedFaces=marked.tolist(),markedVertices=pervertex,
                rawUnsmoothedAnchorCombinedMarkedTurnDegrees=rawturn,
                interpretation='At the marked edge anchor movement alone sharpens more than the combined result. Offset rotation partially counteracts that local anchor-induced kink. Both fields vary spatially; neither ablation diagnoses all distortion. A mixed UV/interpolated anchor boundary has one 4.12 mm anchor-smoothing adjustment. Removing anchor smoothing altogether makes this marked edge worse, so the diagnosis does not justify disabling it globally.',
                inputHashes=hashes,codeHashes={x.name:digest(x) for x in code.iterdir()},existingMeshesUnchanged=True,adoptedAsDefault=False)
    assert all(digest(p)==sha for p,sha in hashes.items())
    (folder/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report[k] for k in ['savedInitialMaximumReproductionErrorMm','variants','rawUnsmoothedAnchorCombinedMarkedTurnDegrees']},indent=2),flush=True)
    render(folder,s,analysis,cfg,variants)
    assert all(digest(p)==sha for p,sha in hashes.items())
    (folder/'index.html').write_text('<meta charset="utf-8"><title>2B initial-transfer decomposition</title><style>body{background:#18202a;color:white;font:18px system-ui}img{width:100%}</style><h1>2B initial transfer: anchors and offset rotation</h1><p>Source reconstruction, anchor-only transfer, rotation-only at source anchors, combined saved initial transfer. Diagnostic ablations, not accepted fits. Source UV normal maps retained in all columns. Existing inputs unchanged.</p><a href="report.json">Measurements and per-vertex vectors</a><img src="comparison-mapped.png"><img src="comparison-geometry.png"><h2>Marked rear area</h2><img src="marked-area-mapped.png"><img src="marked-area-geometry.png">',encoding='utf-8')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);args=parser.parse_args();run(args.output)
