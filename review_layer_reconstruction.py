"""Compare original normal-mapped shading and coupled/uncoupled reconstruction."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from garment_analysis import digest
from clean_reference import normals
from compare_af_bases import closest_surface
from reconstruct_gear_normals import GearNormalField
from surface_diagnostics import raster
from review_garment_batch import bounds_for
from mesh_crossings import crossing_pairs


def run(base,corrected,diagnostics):
    base=Path(base);out=Path(corrected);diag=Path(diagnostics)
    s=np.load(base/'reconstruction/normal-map-reference.npz');new=np.load(out/'normal-map-reference.npz');flat=np.load(base/'prepared/control.npz')['position'];t=s['triangles'];analysis=json.loads((base/'analysis.json').read_text());config=json.loads((base.parent/'config.json').read_text())
    field=GearNormalField(s,config['snapshot'],config['assets']);skin=np.zeros(len(t),bool);skin[np.array(analysis['skinFace'])]=True
    colors=np.where(skin[:,None],[111,173,195],[220,180,115]);stages=[('Original + normal map',flat),('Current reconstruction',s['position']),('Separation constrained',new['position'])]
    normals_by_stage=[None]+[normals(v,t)[t] for _,v in stages[1:]]
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21);sample=np.load(diag/'samples.npz');results={}
    crossing_sets={};contact_audit={}
    for side in ['left','right']:
        cloth=sample[side+'_clothFace'];skinf=sample[side+'_skinFace'];results[side]={}
        crossing_sets[side]={}
        for label,v in stages:
            query=v[t[cloth]].mean(1);_,face,bary=closest_surface(query,v[t[skinf]])
            foot=np.einsum('ni,nij->nj',bary,v[t[skinf[face]]]);nv=normals(v,t);n=np.einsum('ni,nij->nj',bary,nv[t[skinf[face]]]);n/=np.maximum(np.linalg.norm(n,axis=1),1e-12)[:,None];gap=np.sum((query-foot)*n,axis=1)
            hits=crossing_pairs(v[t[cloth]],v[t[skinf]])
            if len(hits):
                shared=np.any(t[cloth[hits[:,0]],:,None]==t[skinf[hits[:,1]],None,:],axis=(1,2));hits=hits[~shared]
            results[side][label]=dict(samples=len(cloth),overlapSamplesOver01Mm=int((gap<-.1).sum()),minimumGapMm=float(gap.min()),triangleCrossingPairs=int(len(hits)))
            crossing_sets[side][label]=set(zip(cloth[hits[:,0]].tolist(),skinf[hits[:,1]].tolist()))
        original=crossing_sets[side][stages[0][0]];corrected_pairs=crossing_sets[side][stages[2][0]]
        results[side]['sourceContactAudit']=dict(originalPairs=sorted(original),correctedPairs=sorted(corrected_pairs),newCrossingPairs=sorted(corrected_pairs-original))
        bad=np.flatnonzero(gap<-.1)
        contact_audit[side]=dict(originalPairs=sorted(original),correctedPairs=sorted(corrected_pairs),newPairs=sorted(corrected_pairs-original),removedReconstructionPairs=len(crossing_sets[side][stages[1][0]]-corrected_pairs),negativeSamples=[dict(clothFace=int(cloth[i]),nearestSkinFace=int(skinf[face[i]]),bary=bary[i].tolist(),gapMm=float(gap[i])) for i in bad])
        print(side,results[side],flush=True)
    all_points=np.r_[flat,s['position'],new['position']]
    lo,hi=sample['right_bounds'];roi=np.all(flat[t].max(1)>=lo,axis=1)&np.all(flat[t].min(1)<=hi,axis=1)
    for filename,selection,size,views in [('shoulder-comparison.png',roi,(540,440),['front','back']),('full-comparison.png',np.ones(len(t),bool),(540,550),['front','back','side'])]:
        ids=np.flatnonzero(selection);width,height=size
        image=Image.new('RGB',(width*3,height*len(views)+80),'#18202a');draw=ImageDraw.Draw(image)
        for row,view in enumerate(views):
            if filename.startswith('shoulder'):
                bounds=(lo[0],hi[0],lo[1],hi[1]) if view=='front' else (-hi[0],-lo[0],lo[1],hi[1])
            else:bounds=bounds_for(all_points,view)
            def sampler(face,bary):
                f=ids[face];bc=np.einsum('ni,nij->nj',bary,s['sourceBarycentric'][f]);return field.sample(s['sourceFace'][f],bc)
            for col,(label,v) in enumerate(stages):
                n=None if col==0 else normals_by_stage[col][selection]
                layer,_,_=raster(v[t[selection]],view,bounds,(width,height-40),vertex_normals=n,normal_sampler=sampler if col==0 else None,face_colors=colors[selection],tight_bounds=True)
                image.paste(layer,(width*col,height*row+36));draw.text((width*col+12,height*row+6),view.title()+' / '+label,font=font,fill='white')
        draw.text((12,height*len(views)+15),'Teal: skin. Gold: cloth. Original uses source normal map; reconstructed columns use geometry normals.',font=font,fill='white');image.save(out/filename)
    (out/'comparison-report.json').write_text(json.dumps(dict(inputHashes={str(p):digest(p) for p in [base/'prepared/control.npz',base/'reconstruction/normal-map-reference.npz',out/'normal-map-reference.npz',diag/'samples.npz']},shoulders=results,scope='Same source-defined shoulder regions; independent nearest-surface checks and complete triangle crossing checks within each ROI. Full garment collision acceptance remains separate.'),indent=2)+'\n')
    (out/'remaining-contact-audit.json').write_text(json.dumps(contact_audit,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',required=True);p.add_argument('--corrected',required=True);p.add_argument('--diagnostics',required=True);a=p.parse_args();run(a.base,a.corrected,a.diagnostics)
