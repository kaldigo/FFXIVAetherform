"""Trace annotated front-drape dimples through source and reconstruction stages."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial import cKDTree
from diagnose_scorpion_reconstruction import load_stages,render_comparison
from review_garment_batch import bounds_for
from surface_diagnostics import raster
from clean_reference import normals
from reconstruct_gear_normals import GearNormalField
from garment_analysis import digest

BASE=Path('outputs/nine-outfit-current-v1/c0201e6043_top/run')
OUT=Path('outputs/ao-dai-dimple-diagnosis-v1')


def run():
    if OUT.exists():raise ValueError('Use a new output directory')
    OUT.mkdir(parents=True);s,stages,replay=load_stages(BASE);t=s['triangles'];p=stages['separated'];fitted=np.load('outputs/all-analyzed-drapes-v1/ao-dai/mesh.npz')['position'];current=np.load(BASE/'deformation/construction.npz');new=np.load('outputs/all-analyzed-drapes-v1/ao-dai/construction.npz');selected=new['domainFace']&~current['domainFace'];ids=np.flatnonzero(selected);vertices=np.unique(t[selected]);bounds=bounds_for(np.r_[p[vertices],np.load(BASE/'deformation/mesh.npz')['position'][vertices],fitted[vertices]],'front')
    _,face,bary=raster(fitted[t[selected]],'front',bounds,(500,490),tight_bounds=True)
    # Pixel centers supplied by the user's circles in the existing comparison.
    circles=[(1253,131),(1248,171),(1185,279),(1194,332),(1190,393)];picked=[]
    for x,y in circles:
        px,py=x-1000,y-38;hit=int(face[py,px]);assert hit>=0;fi=int(ids[hit]);bc=bary[py,px];q=bc@p[t[fi]];picked.append((fi,bc,q))
    cfg=json.loads((BASE.parent/'config.json').read_text());field=GearNormalField(s,cfg['snapshot'],cfg['assets']);columns=[('Original + normal map',stages['linear'],'source'),('Linear / geometry',stages['linear'],'geometry'),('Curved scaffold',stages['curved'],'geometry'),('Normal integration',stages['normalIntegrated'],'geometry'),('Layer separation',p,'geometry'),('Support-driven AF',fitted,'geometry')]
    colors=np.tile([111,173,195],(len(t),1));render_comparison(OUT,'front-reconstruction-stages.png',columns,s,field,colors,selected,['front'],(360,700))
    image=Image.new('RGB',(6*320,5*310+75),'#18202a');draw=ImageDraw.Draw(image);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',18);records=[];native=np.asarray(s['fixedNativeVertex']);native_tree=cKDTree(stages['linear'][native]);protected=np.asarray(json.loads((BASE/'analysis.json').read_text())['reconstructionProtectedVertices']);protected_mask=np.zeros(len(p),bool);protected_mask[protected]=True
    for row,(fi,bc,q) in enumerate(picked):
        local=selected&(np.linalg.norm(p[t].mean(1)-q,axis=1)<32);local_ids=np.flatnonzero(local);near_vertices=np.unique(t[local]);dist,ni=native_tree.query(q);anchor=int(native[ni]);record=dict(circle=row+1,pixel=circles[row],face=fi,sourceFace=int(s['sourceFace'][fi]),sourceUv=(bc@s['uv'][fi]).tolist(),reconstructionPositionMm=q.tolist(),nearestNativeVertex=anchor,nearestNativeDistanceMm=float(dist),nativePositionMm=stages['linear'][anchor].tolist(),protectedVerticesIn32Mm=int(protected_mask[near_vertices].sum()),stages={})
        for col,(label,v,mode) in enumerate(columns):
            center=bc@v[t[fi]];local_bounds=(center[0]-24,center[0]+24,center[1]-24,center[1]+24)
            def sampler(face,bb):
                f=local_ids[face];return field.sample(s['sourceFace'][f],np.einsum('ni,nij->nj',bb,s['sourceBarycentric'][f]))
            layer,_,_=raster(v[t[local]],'front',local_bounds,(320,270),vertex_normals=normals(v,t)[t[local]],normal_sampler=sampler if mode=='source' else None,tight_bounds=True);image.paste(layer,(col*320,row*310+30));draw.text((col*320+5,row*310+5),str(row+1)+' / '+label,font=font,fill='white')
            previous=stages['curved'] if col in (3,4) else stages['linear'];move=np.linalg.norm((v-previous)[near_vertices],axis=1);record['stages'][label]=dict(movementFromScaffoldOrLinearP95Mm=float(np.percentile(move,95)),movementMaximumMm=float(move.max()))
        records.append(record)
    draw.text((12,5*310+10),'Rows follow the five user-circled sites from top to bottom. 48 mm local windows; source-addressed patches.',font=font,fill='white');draw.text((12,5*310+40),'Original uses actual texture normals; other columns use independently recalculated geometry normals.',font=font,fill='white');image.save(OUT/'circled-dimple-stages.png')
    paths=[BASE/'reconstruction/normal-map-reference.npz',BASE/'reconstruction/coupling.npz',BASE/'prepared/control.npz',Path('outputs/all-analyzed-drapes-v1/ao-dai/mesh.npz')]
    report=dict(nativeBarycentricReplayMaximumMm=replay,sites=records,inputHashes={str(f):digest(f) for f in paths},note='Diagnostic only; no geometry or solver settings changed.')
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');np.savez_compressed(OUT/'sites.npz',face=np.array([x[0] for x in picked]),bary=np.array([x[1] for x in picked]),selectedFace=selected);print(json.dumps(records,indent=2),flush=True)


if __name__=='__main__':run()
