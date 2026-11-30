"""Package audited static repairs separately from the immutable timed study."""
import argparse,json,html
from pathlib import Path
import numpy as np


def run(study,reductions,output):
    from garment_analysis import digest
    from garment_simplification import movement_targets,require_reduction_quality
    from reference_surface import write_obj,unit
    from reconstruct_gear_normals import GearNormalField
    from render_garment_materials import calibration,material_frames,MaterialSampler
    from render_density_reduction import reduced_sampler
    from review_garment_batch import bounds_for
    from surface_diagnostics import raster
    from PIL import Image,ImageDraw,ImageFont
    study=Path(study);repairs=Path(reductions);out=Path(output);out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((study/'study.json').read_text());records=[];overrides={}
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',17)
    for job in manifest['jobs']:
        model=job['model'];case=Path(job['folder']);result=json.loads((case/'result.json').read_text());cfg=json.loads((case/'config.json').read_text())
        target=out/model;target.mkdir();correction=repairs/model/'report.json'
        if correction.exists():
            replay=json.loads(correction.read_text());require_reduction_quality(replay['audit'],replay['reduction'])
            result.update(staticMesh=str((repairs/model/'mesh.npz').resolve()),reduction=replay['reduction'],reductionAudit=replay['audit'])
            overrides[model]={k:result[k] for k in ['staticMesh','reduction','reductionAudit']}
            binding=np.load(case/'geometry/bindings/bindings.npz');af=np.load(cfg['finalDensityReference']);atlas=np.load(cfg['bodyAtlas'])
            low=dict(np.load(result['staticMesh']));targets=movement_targets(low,binding,af,atlas['bodyTriangles'])
            np.savez_compressed(target/'movement-targets.npz',**targets)
            write_obj(target/'AF-density.obj',low['position'],low['triangles'],low['normal'],low['uv'],low['group'])
        require_reduction_quality(result['reductionAudit'],result['reduction'])
        g=case/'geometry';source=np.load(g/'prepared/source-reference.npz');high=np.load(g/'reconstruction/normal-map-reference.npz');low=dict(np.load(result['staticMesh']))
        analysis=json.loads((g/'analysis.json').read_text());field=GearNormalField(source,cfg['snapshot'],cfg['assets']);signs=calibration(source,field)
        native=dict(position=source['sourcePosition'].reshape(-1,3),triangles=np.arange(source['sourcePosition'].size//3).reshape(-1,3))
        frames,_=material_frames(high['position'],high['triangles'],high,field,signs);recon=MaterialSampler(high,field,frames)
        parent,bc=high['sourceFace'],high['sourceBarycentric'];frames=tuple(unit(np.einsum('fci,fij->fcj',bc,getattr(field,k)[parent])) for k in ['n','t','b'])
        final,_=reduced_sampler(low,high,field,frames,signs)
        roles=analysis['materialRoles'];skin=lambda mat:np.array([roles[str(m)]['role']=='skin' for m in mat])
        datasets=[('Original vanilla',native,field.sample,skin(source['sourceMaterial'])),('Reconstructed vanilla',high,recon.sample,skin(high['sourceMaterial'][high['sourceFace']])),('Final AF fit',low,final.sample,skin(low['material']))]
        points=np.concatenate([mesh['position'] for _,mesh,_,_ in datasets]);im=Image.new('RGB',(1350,1210),'#18202a');draw=ImageDraw.Draw(im)
        for col,(label,mesh,sampler,sk) in enumerate(datasets):
            for row,view in enumerate(['front','back','side']):
                bounds=bounds_for(points,view)
                if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
                picture,_,_=raster(mesh['position'][mesh['triangles']],view,bounds,(450,340),normal_sampler=sampler,face_colors=np.where(sk[:,None],[111,173,195],[220,180,115]),tight_bounds=True)
                im.paste(picture,(450*col,45+375*row));draw.text((450*col+8,12+375*row),view.title()+' / '+label,font=font,fill='white')
        draw.text((10,1155),job['name']+' / original normal maps ON, unchanged strengths',font=font,fill='white')
        draw.text((10,1183),'Static candidates; same camera and light. Movement/game export acceptance is separate.',font=font,fill='white');im.save(target/'comparison.png')
        rec=dict(model=model,name=job['name'],staticMesh=result['staticMesh'],sha256=digest(result['staticMesh']),triangles=len(low['triangles']),
            reductionMaximumSampledErrorMm=max(result['reductionAudit']['highToReducedMm']['maximum'],result['reductionAudit']['reducedToHighMm']['maximum']),
            novelOrientationFlags=len(result['reduction']['novelOrientationFlagFaces']),sourceResult=str((case/'result.json').resolve()),
            reductionCorrectionReport=str(correction.resolve()) if correction.exists() else None,
            movementStatus='Targets regenerated; conversion validation tracked separately' if correction.exists() else result['status'])
        (target/'static-result.json').write_text(json.dumps(rec,indent=2));records.append(rec);print('FINAL REVIEW',model,flush=True)
        for x in [source,high]:x.close()
    (out/'reduction-overrides.json').write_text(json.dumps(overrides,indent=2));(out/'static-meshes.json').write_text(json.dumps(records,indent=2))
    for page in range(2):
        sheet=Image.new('RGB',(1800,1300),'#18202a');d=ImageDraw.Draw(sheet)
        d.text((10,8),'Front: Original / Reconstruction / AF fit       |       Rear: same order. Original normal maps ON.',font=font,fill='white')
        for row,r in enumerate(records[page*5:(page+1)*5]):
            d.text((10,45+250*row),r['name'],font=font,fill='white');src=Image.open(out/r['model']/'comparison.png')
            for view,y in enumerate([45,420]):
                for col in range(3):sheet.paste(src.crop((450*col,y,450*(col+1),y+340)).resize((300,227)),((3*view+col)*300,70+250*row))
        sheet.save(out/f'overview-{page+1}.png')
    cards=''.join('<section><h2>'+html.escape(r['name'])+'</h2><img loading="lazy" src="'+r['model']+'/comparison.png"><p>Sampled reduction error: '+f"{r['reductionMaximumSampledErrorMm']:.3f}"+' mm. <a href="'+r['model']+'/static-result.json">Static mesh and provenance</a></p></section>' for r in records)
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Repaired adaptive static fits</title><style>body{background:#18202a;color:white;font:17px system-ui;padding:24px}img{width:100%}a{color:#8edcfa}section{border-top:1px solid #536579;margin:25px 0}</style><h1>Repaired adaptive static fits</h1><p>All ten native inputs were run afresh in the timed study. Two reductions received a fourth quality-refinement pass using those unchanged fitted inputs. Original timing records are retained separately; no fresh full-process timing is claimed for these two final reductions. Movement targets were regenerated for their changed topology; conversion validation is tracked separately.</p>'+cards,encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',required=True);p.add_argument('--reductions',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.study,a.reductions,a.output)
