"""Matched final-shape review of saved uniform 2x/4x and repaired adaptive fits."""
import argparse,hashlib,html,json
from itertools import combinations
from pathlib import Path
import numpy as np


def run(baseline,adaptive,output,geometry_details=(),one_x=None):
    from PIL import Image,ImageDraw,ImageFont
    from reconstruct_gear_normals import GearNormalField
    from render_garment_materials import calibration
    from render_density_reduction import reduced_sampler
    from reference_surface import unit,areas
    from garment_simplification import surface_distances,stats
    from review_garment_batch import bounds_for
    from surface_diagnostics import raster
    base=Path(baseline);adaptive=Path(adaptive);out=Path(output);out.mkdir(parents=True,exist_ok=False)
    records=[];manifest=json.loads((adaptive/'static-meshes.json').read_text());font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',17)
    one_cases={j['model']:Path(j['folder']) for j in json.loads((Path(one_x)/'study.json').read_text())['jobs'] if j['factor']==1} if one_x else {}
    column_names=['Original vanilla']+(['Uniform 1x'] if one_x else [])+['Uniform 2x','Uniform 4x','Adaptive']
    digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    for spec in manifest:
        model=spec['model'];folder=out/model;folder.mkdir();adaptive_case=Path(spec['sourceResult']).parent;cfg=json.loads((adaptive_case/'config.json').read_text());source=np.load(adaptive_case/'geometry/prepared/source-reference.npz')
        field=GearNormalField(source,cfg['snapshot'],cfg['assets']);signs=calibration(source,field);analysis=json.loads((adaptive_case/'geometry/analysis.json').read_text());roles=analysis['materialRoles']
        skin=lambda mat:np.array([roles[str(int(m))]['role']=='skin' for m in mat])
        native=dict(position=source['sourcePosition'].reshape(-1,3),triangles=np.arange(source['sourcePosition'].size//3).reshape(-1,3))
        datasets=[('Original vanilla',native,field.sample,skin(source['sourceMaterial']))];checks={};hashes={}
        versions=([('Uniform 1x',one_cases[model])] if one_x else [])+[('Uniform 2x',base/'2x/new'/model),('Uniform 4x',base/'4x/new'/model),('Adaptive',adaptive_case)]
        for label,case in versions:
            r=json.loads((case/'result.json').read_text())
            if not r.get('staticMesh'):
                checks[label]=dict(status='failed',error=r.get('error'));datasets.append((label,None,None,None));continue
            path=Path(spec['staticMesh']) if label=='Adaptive' else Path(r['staticMesh']);low=dict(np.load(path));high=np.load(case/'geometry/reconstruction/normal-map-reference.npz')
            parent,bc=high['sourceFace'],high['sourceBarycentric'];frames=tuple(unit(np.einsum('fci,fij->fcj',bc,getattr(field,k)[parent])) for k in ['n','t','b'])
            sampler,_=reduced_sampler(low,high,field,frames,signs);datasets.append((label,low,sampler.sample,skin(low['material'])));hashes[str(path)]=digest(path)
            q=low['position'][low['triangles']]
            checks[label]=dict(triangles=len(q),collapsedTriangles=int((areas(q)<1e-9).sum()),
                reductionMaximumSampledErrorMm=spec['reductionMaximumSampledErrorMm'] if label=='Adaptive' else max(r['reductionAudit']['highToReducedMm']['maximum'],r['reductionAudit']['reducedToHighMm']['maximum']),
                novelReductionOrientationFlags=spec['novelOrientationFlags'] if label=='Adaptive' else len(r['reduction']['novelOrientationFlagFaces']))
            high.close()
        points=np.concatenate([mesh['position'] for _,mesh,_,_ in datasets if mesh is not None]);im=Image.new('RGB',(450*len(datasets),1210),'#18202a');draw=ImageDraw.Draw(im)
        for col,(label,mesh,sampler,sk) in enumerate(datasets):
            for row,view in enumerate(['front','back','side']):
                if mesh is None:
                    draw.text((450*col+8,12+375*row),view.title()+' / '+label+' FAILED',font=font,fill='#ffb0a0');continue
                bounds=bounds_for(points,view)
                if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
                picture,_,_=raster(mesh['position'][mesh['triangles']],view,bounds,(450,340),normal_sampler=sampler,face_colors=np.where(sk[:,None],[111,173,195],[220,180,115]),tight_bounds=True)
                im.paste(picture,(450*col,45+375*row));draw.text((450*col+8,12+375*row),view.title()+' / '+label,font=font,fill='white')
        draw.text((10,1155),spec['name']+' / final reduced meshes; original normal maps ON',font=font,fill='white')
        draw.text((10,1183),'Matched cameras/light. Saved solver revisions differ; this is final-result review, not a density-only experiment.',font=font,fill='white');im.save(folder/'comparison.png')
        if model in geometry_details:
            bare=Image.new('RGB',(450*(len(datasets)-1),1210),'#18202a');draw=ImageDraw.Draw(bare)
            for col,(label,mesh,_,sk) in enumerate(datasets[1:]):
                if mesh is None:
                    draw.text((450*col+8,12),label+' FAILED',font=font,fill='#ffb0a0');continue
                sampler=lambda faces,bary,m=mesh:unit(np.einsum('ni,nij->nj',bary,m['normal'][faces]))
                for row,view in enumerate(['front','back','side']):
                    bounds=bounds_for(points,view)
                    if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
                    picture,_,_=raster(mesh['position'][mesh['triangles']],view,bounds,(450,340),normal_sampler=sampler,face_colors=np.where(sk[:,None],[111,173,195],[220,180,115]),tight_bounds=True)
                    bare.paste(picture,(450*col,45+375*row));draw.text((450*col+8,12+375*row),view.title()+' / '+label,font=font,fill='white')
            draw.text((10,1155),spec['name']+' / geometry only, fresh smooth normals',font=font,fill='white');draw.text((10,1183),'Texture normals OFF in all compared columns; diagnostic view of the underlying final surface.',font=font,fill='white');bare.save(folder/'geometry.png')
        differences=[]
        for ia,ib in combinations(range(1,len(datasets)),2):
            if datasets[ia][1] is None or datasets[ib][1] is None:continue
            la,ma,_,_=datasets[ia];lb,mb,_,_=datasets[ib];qa=ma['position'][ma['triangles']];qb=mb['position'][mb['triangles']];ka=np.c_[ma['material'],ma['sourcePart']];kb=np.c_[mb['material'],mb['sourcePart']];ar=areas(qa);br=areas(qb);values=[[],[]];weights=[[],[]];regions=[]
            for key in np.unique(ka,axis=0):
                a=np.flatnonzero(np.all(ka==key,axis=1));b=np.flatnonzero(np.all(kb==key,axis=1));assert len(b),'Lost material/part domain'
                metrics=[]
                for side,(ids,q,aa,target) in enumerate([(a,qa,ar,qb[b]),(b,qb,br,qa[a])]):
                    total=float(aa[ids].sum());n=max(12,round(800*total/float(aa.sum())));chosen=ids[np.searchsorted(np.cumsum(aa[ids]),(np.arange(n)+.5)*total/n)]
                    distance=surface_distances(q[chosen].mean(1),target);values[side].extend(distance.tolist());weights[side].extend([total/n]*n);metrics.append(stats(distance))
                regions.append(dict(material=int(key[0]),sourcePart=int(key[1]),aToB=metrics[0],bToA=metrics[1]))
            distance=np.r_[values[0],values[1]];weight=np.r_[weights[0],weights[1]];order=np.argsort(distance);cdf=np.cumsum(weight[order]);p95=float(distance[order[np.searchsorted(cdf,.95*cdf[-1])]])
            differences.append(dict(a=la,b=lb,areaWeightedRmsSeparationMm=float(np.sqrt(np.average(distance**2,weights=weight))),areaWeightedP95SeparationMm=p95,maximumSampledSeparationMm=float(distance.max()),regions=regions))
        record=dict(model=model,name=spec['name'],geometry=checks,pairwiseSurfaceSeparations=differences,inputHashes=hashes,geometryOnlyRender=model in geometry_details)
        (folder/'report.json').write_text(json.dumps(record,indent=2));records.append(record);source.close();print('QUALITY',model,flush=True)
    summary=dict(cases=records,scope='Current saved final static results, all normal maps at original strengths. Uniform baseline and repaired adaptive use different shared solver revisions. Separation is deterministic area-distributed nearest-surface sampling within native material/part domains; not error against an authored AF fit, not an exhaustive maximum, and nearby sheets may match. Reduction error measures retention of each method own high-resolution fit, not accuracy against vanilla. No animation/physics comparison or new crossing audit.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    for page in range(2):
        sheet=Image.new('RGB',(500*len(column_names),1320),'#18202a');d=ImageDraw.Draw(sheet);d.text((10,8),'Front: '+' / '.join(column_names)+'       |       Rear: same order. Normal maps ON.',font=font,fill='white')
        for row,r in enumerate(records[page*5:(page+1)*5]):
            d.text((10,45+250*row),r['name'],font=font,fill='white');src=Image.open(out/r['model']/'comparison.png')
            for view,y in enumerate([45,420]):
                for col in range(len(column_names)):sheet.paste(src.crop((450*col,y,450*(col+1),y+340)).resize((250,189)),((len(column_names)*view+col)*250,75+250*row))
        sheet.save(out/f'overview-{page+1}.png')
    cards=''.join('<section><h2>'+html.escape(r['name'])+'</h2><img loading="lazy" src="'+r['model']+'/comparison.png"><p><a href="'+r['model']+'/report.json">Geometry checks and surface separations</a>'+(' · <a href="'+r['model']+'/geometry.png">Geometry without texture normals</a>' if r['geometryOnlyRender'] else '')+'</p></section>' for r in records)
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Final density quality comparison</title><style>body{background:#18202a;color:white;font:17px system-ui;padding:24px}img{width:100%}a{color:#8edcfa}section{border-top:1px solid #536579;margin:25px 0}</style><h1>'+' / '.join(column_names)+'</h1><p>Matched static cameras/light and original normal maps. Uses corrected final adaptive reductions, not the failed initial adaptive study. All versions use the same nominal final AF-density cap; already-coarser meshes are retained and feature/quality protections can retain extra triangles. Shared solver revisions differ, so this compares available results rather than isolating density alone. Failed runs are shown explicitly. Surface separation is disagreement between results, not accuracy against an authored AF target.</p>'+cards,encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--baseline',default='outputs/proxy-density-ten-v1');p.add_argument('--adaptive',default='outputs/adaptive-density-repaired-final-v1');p.add_argument('--output',required=True);p.add_argument('--geometry-details',nargs='*',default=[]);p.add_argument('--one-x');a=p.parse_args();run(a.baseline,a.adaptive,a.output,a.geometry_details,a.one_x)
