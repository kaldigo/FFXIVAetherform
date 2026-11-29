"""Trace shoulder clearance through unchanged source/reconstruction/refit stages."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from compare_af_bases import closest_surface
from clean_reference import normals
from garment_analysis import digest
from garment_pipeline import stats
from surface_diagnostics import raster
from reconstruct_gear_normals import GearNormalField

BASE=Path('outputs/ten-piece-generic-v2/c0201e0694_top/run')
OUT=Path('outputs/etoile-shoulder-diagnosis-v1')


def ablate(stages, triangles, sample, source_face, source_barycentric, field):
    """Use a frozen native skin address so changing nearest points cannot mask cause."""
    flat, curve, reconstructed = [v for _,v in stages[:3]]
    cloth = sample['clothFace']; skin = sample['skinFace']
    query = flat[triangles[cloth]].mean(1)
    _, face, bary = closest_surface(query, flat[triangles[skin]])
    footface = skin[face]
    # Separate skin normals avoid contamination at material junctions.
    vertices, inverse = np.unique(triangles[skin], return_inverse=True)
    skin_t = inverse.reshape(-1,3)
    normal = np.einsum('ni,nij->nj',bary,normals(flat[vertices],skin_t)[skin_t[face]])
    normal /= np.maximum(np.linalg.norm(normal,axis=1),1e-12)[:,None]
    at_skin = lambda v: np.einsum('ni,nij->nj',bary,v[triangles[footface]])
    at_cloth = lambda v: v[triangles[cloth]].mean(1)
    variants = dict(native=(flat,flat),clothCurveOnly=(curve,flat),
                    skinCurveOnly=(flat,curve),bothCurves=(curve,curve),
                    clothNormalReliefOnly=(reconstructed,curve),
                    skinNormalReliefOnly=(curve,reconstructed),
                    bothReconstructed=(reconstructed,reconstructed))
    gaps = {key:np.sum((at_cloth(c)-at_skin(s))*normal,axis=1)
            for key,(c,s) in variants.items()}
    affected = gaps['bothReconstructed'] < -.1
    contributions = dict(skinCurveOutward=at_skin(curve)-at_skin(flat),
                         clothCurveOutward=at_cloth(curve)-at_cloth(flat),
                         skinReliefOutward=at_skin(reconstructed)-at_skin(curve),
                         clothReliefOutward=at_cloth(reconstructed)-at_cloth(curve))
    native_bary = np.einsum('ni,nij->nj',bary,source_barycentric[footface])
    n = field.sample(source_face[footface],native_bary)
    authored = field.sample(source_face[footface],native_bary,texture=False)
    angles = np.degrees(np.arccos(np.clip(np.sum(n*authored,axis=1),-1,1)))
    record = dict(frozenSourceFootprint=True,
                  variants={key:dict(overlapSamples=int((gap<-.1).sum()),minimumGapMm=float(gap.min()),p05GapMm=float(np.percentile(gap,5))) for key,gap in gaps.items()},
                  affectedSamples=int(affected.sum()),
                  sourceCoveredAffectedSamples=int((affected&(gaps['native']>0)).sum()),
                  affectedContributionsMeanMm={key:float(np.mean(np.sum(delta*normal,axis=1)[affected])) for key,delta in contributions.items()},
                  hiddenSkinNormalMapAngleDegrees=stats(angles[affected]))
    return record, dict(**gaps,sourceSkinFace=footface,sourceSkinBarycentric=bary,sourceSkinNormal=normal)


def run():
    if OUT.exists():raise ValueError('Use a new diagnostic directory')
    OUT.mkdir(parents=True);reference=BASE/'reconstruction/normal-map-reference.npz';s=np.load(reference);t=s['triangles'];regions=np.load('outputs/etoile-support-analysis-v1/analysis.npz')['sourceRegion'];analysis=json.loads((BASE/'analysis.json').read_text());skin=np.zeros(len(t),bool);skin[np.array(analysis['skinFace'])]=True
    stages=[('Native flat',np.load(BASE/'prepared/control.npz')['position']),('Authored curve',s['authoredCurveBaseline']),('Normal reconstruction',s['position']),('Initial AF',np.load(BASE/'refit/attachments.npz')['initialBodyRotationPosition']),('Edge-fitted AF',np.load(BASE/'refit/mesh.npz')['position']),('Current AF',np.load(BASE/'postprocess/mesh.npz')['position'])]
    config=json.loads((BASE.parent/'config.json').read_text());field=GearNormalField(np.load(BASE/'prepared/source-reference.npz'),config['snapshot'],config['assets'])
    source=stages[0][1];centres=source[t].mean(1);results={};samples={};ablations={};ablation_samples={}
    for part,skinpart in [(7,1),(14,0)]:
        panel=regions==part;low=source[t[panel]].min((0,1))-10;high=source[t[panel]].max((0,1))+10;cloth=np.flatnonzero(~skin&np.all((centres>=low)&(centres<=high),axis=1));skinf=np.flatnonzero(skin&(regions==skinpart));side='left' if source[t[panel]].mean((0,1))[0]<0 else 'right';results[side]={};samples[side]=dict(clothFace=cloth,skinFace=skinf,bounds=np.array([low,high]))
        for label,v in stages:
            query=v[t[cloth]].mean(1);d,f,b=closest_surface(query,v[t[skinf]]);foot=np.einsum('ni,nij->nj',b,v[t[skinf[f]]]);n=normals(v,t);normal=np.einsum('ni,nij->nj',b,n[t[skinf[f]]]);normal/=np.maximum(np.linalg.norm(normal,axis=1),1e-12)[:,None];gap=np.sum((query-foot)*normal,axis=1);negative=gap<-.1
            results[side][label]=dict(samples=len(query),insideSkinOver01Mm=int(negative.sum()),minimumSignedGapMm=float(gap.min()),p05SignedGapMm=float(np.percentile(gap,5)),penetrationMm=stats(-gap[negative]));samples[side][label.replace(' ','_')+'Gap']=gap
            print(side,label,results[side][label],flush=True)
        ablations[side],data=ablate(stages,t,samples[side],s['sourceFace'],s['sourceBarycentric'],field)
        ablation_samples.update({side+'_'+key:value for key,value in data.items()})
    paths=[reference,BASE/'prepared/control.npz',BASE/'refit/mesh.npz',BASE/'postprocess/mesh.npz',Path('outputs/etoile-support-analysis-v1/analysis.npz')];report=dict(scope='Cloth centroid signed distance to the corresponding garment skin arm. Negative means behind the sampled outward skin surface; finite local diagnostic, not full collision acceptance.',inputHashes={str(p):digest(p) for p in paths},regions=results)
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');np.savez_compressed(OUT/'samples.npz',**{side+'_'+key:value for side,record in samples.items() for key,value in record.items()})
    (OUT/'reconstruction-ablation.json').write_text(json.dumps(ablations,indent=2)+'\n');np.savez_compressed(OUT/'reconstruction-ablation.npz',**ablation_samples)
    # Source-addressed ROI is retained for all stages; no per-stage refocusing.
    side='right';record=samples[side];lo,hi=record['bounds'];roi=np.all(source[t].max(1)>=lo,axis=1)&np.all(source[t].min(1)<=hi,axis=1);colors=np.where(skin[:,None],[111,173,195],[220,180,115]);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20);im=Image.new('RGB',(1800,1000),'#18202a');draw=ImageDraw.Draw(im)
    for row,view in enumerate(['front','back']):
        bounds=(lo[0],hi[0],lo[1],hi[1]) if view=='front' else (-hi[0],-lo[0],lo[1],hi[1])
        roi_ids=np.flatnonzero(roi)
        def sampler(ids,bary):
            faces=roi_ids[ids];bc=np.einsum('ni,nij->nj',bary,s['sourceBarycentric'][faces]);return field.sample(s['sourceFace'][faces],bc)
        for col,index in enumerate([0,1,2,3,4,5]):
            label,v=stages[index];normal=normals(v,t);layer,_,_=raster(v[t[roi]],view,bounds,(300,430),vertex_normals=normal[t[roi]],normal_sampler=sampler if index==0 else None,face_colors=colors[roi],tight_bounds=True);im.paste(layer,(col*300,row*480+40));draw.text((col*300+8,row*480+8),'Original + normal map' if index==0 else label,font=font,fill='white')
    draw.text((12,965),'Original shading uses actual source normal map. Rebuilt stages use geometry normals. Teal skin; gold cloth.',font=font,fill='white');im.save(OUT/'shoulder-stage-comparison.png')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',default=str(OUT));args=parser.parse_args();OUT=Path(args.output);run()
