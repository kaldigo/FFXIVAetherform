"""Independent paired fit review, started only after the timed density study."""
import argparse,json,time
from pathlib import Path


def review(root):
    import copy,html
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from garment_analysis import digest
    from reconstruct_gear_normals import GearNormalField
    from reference_surface import unit,areas
    from render_garment_materials import calibration
    from render_density_reduction import reduced_sampler
    from review_garment_batch import bounds_for
    from surface_diagnostics import raster
    from garment_simplification import surface_distances,stats
    from mesh_crossings import crossing_pairs
    root=Path(root);study=json.loads((root/'study.json').read_text());summary=json.loads((root/'summary.json').read_text());out=root/'review'
    if out.exists():raise FileExistsError('Preserve an existing review')
    out.mkdir();models=list(dict.fromkeys(j['model'] for j in study['jobs']));records=[];font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',18);small=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',16)
    def crossing(d,skin):
        p=d['position'][d['triangles']];sf=np.flatnonzero(skin);cf=np.flatnonzero(~skin);pairs=np.empty((0,2),int)
        if len(sf) and len(cf):
            a=p[sf];b=p[cf];a=a.mean(1)[:,None]+.99999*(a-a.mean(1)[:,None]);b=b.mean(1)[:,None]+.99999*(b-b.mean(1)[:,None]);q=crossing_pairs(a,b)
            if len(q):pairs=np.c_[sf[q[:,0]],cf[q[:,1]]]
        ar=areas(p)
        return dict(triangles=len(p),collapsedTriangles=int(np.sum(ar<1e-9)),properSkinClothCrossingPairs=len(pairs),crossingSkinAreaMm2=float(ar[np.unique(pairs[:,0])].sum()),crossingClothAreaMm2=float(ar[np.unique(pairs[:,1])].sum())),pairs
    def differences(a,b):
        result=[];na=a['position'][a['triangles']];nb=b['position'][b['triangles']]
        ka=np.c_[a['material'],a['sourcePart']];kb=np.c_[b['material'],b['sourcePart']]
        for key in np.unique(ka,axis=0):
            ia=np.flatnonzero(np.all(ka==key,axis=1));ib=np.flatnonzero(np.all(kb==key,axis=1))
            if not len(ib):result.append(dict(material=int(key[0]),sourcePart=int(key[1]),missingAt4x=True));continue
            count=max(10,round(4000*len(ia)/len(na)));sa=ia[np.unique(np.linspace(0,len(ia)-1,min(len(ia),count),dtype=int))];sb=ib[np.unique(np.linspace(0,len(ib)-1,min(len(ib),count),dtype=int))]
            da=surface_distances(na[sa].mean(1),nb[ib]);db=surface_distances(nb[sb].mean(1),na[ia]);result.append(dict(material=int(key[0]),sourcePart=int(key[1]),twoToFourMm=stats(da),fourToTwoMm=stats(db)))
        return result
    for model in models:
        folder=out/model;folder.mkdir();jobs={j['factor']:j for j in study['jobs'] if j['model']==model};results={f:json.loads((Path(j['folder'])/'result.json').read_text()) for f,j in jobs.items()};cfg=json.loads((Path(jobs[2]['folder'])/'config.json').read_text());g=Path(jobs[2]['folder'])/'geometry';source=np.load(g/'prepared/source-reference.npz');analysis=json.loads((g/'analysis.json').read_text());field=GearNormalField(source,cfg['snapshot'],cfg['assets']);signs=calibration(source,field);low={};samplers={};skin={};hashes={}
        for factor in [2,4]:
            path=Path(results[factor]['staticMesh']);low[factor]=dict(np.load(path));high=np.load(Path(jobs[factor]['folder'])/'geometry/reconstruction/normal-map-reference.npz');parent=high['sourceFace'];bc=high['sourceBarycentric'];frames=tuple(unit(np.einsum('fci,fij->fcj',bc,getattr(field,k)[parent])) for k in ['n','t','b']);samplers[factor],_=reduced_sampler(low[factor],high,field,frames,signs);skin[factor]=np.array([analysis['materialRoles'][str(m)]['role']=='skin' for m in low[factor]['material']]);hashes[str(path)]=digest(path);high.close()
        native=dict(position=source['sourcePosition'].reshape(-1,3),triangles=np.arange(source['sourcePosition'].size//3).reshape(-1,3),normal=source['sourceNormal']);nskin=np.array([analysis['materialRoles'][str(m)]['role']=='skin' for m in source['sourceMaterial']]);native['skin']=nskin
        datasets=[('Vanilla',native,field.sample,nskin),('2x reduced reference',low[2],samplers[2].sample,skin[2]),('4x reduced reference',low[4],samplers[4].sample,skin[4])];record=dict(model=model,name=jobs[2]['name'],geometry={},visibleCrossingFaces={},pairedSurfaceDifferences=differences(low[2],low[4]),inputHashes=hashes)
        points=np.concatenate([d['position'] for _,d,_,_ in datasets]);image=Image.new('RGB',(1350,1210),'#18202a');draw=ImageDraw.Draw(image)
        for col,(label,d,sampler,sk) in enumerate(datasets):
            audit,pairs=crossing(d,sk);record['geometry'][label]=audit;record['visibleCrossingFaces'][label]={};colors=np.where(sk[:,None],[111,173,195],[220,180,115]);flagged=np.unique(pairs) if len(pairs) else np.array([],int)
            for row,view in enumerate(['front','back','side']):
                bounds=bounds_for(points,view)
                if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
                layer,pix,_=raster(d['position'][d['triangles']],view,bounds,(450,340),normal_sampler=sampler,face_colors=colors,tight_bounds=True);image.paste(layer,(450*col,45+375*row));draw.text((450*col+8,12+375*row),view.title()+' / '+label,font=small,fill='white');record['visibleCrossingFaces'][label][view]=np.intersect1d(pix[pix>=0],flagged).tolist()
        draw.text((10,1157),jobs[2]['name']+' / final density target unchanged',font=font,fill='white');draw.text((10,1185),'Original normal maps and strengths in all columns. Matched cameras/light. Diagnostic rendering, not game PBR.',font=small,fill='white');image.save(folder/'comparison.png');(folder/'report.json').write_text(json.dumps(record,indent=2)+'\n');records.append(record);source.close();print('REVIEW',model,[(k,v['properSkinClothCrossingPairs']) for k,v in record['geometry'].items()],flush=True)
    (root/'quality-summary.json').write_text(json.dumps(dict(scope='Independent static fit review after timed runs. Proper shrunken-triangle crossings are review flags, not visible penetration depths; counts vary with triangulation. Surface distances are sampled within material/original-part domains and may match different nearby sheets. No game animation or physics was simulated.',cases=records),indent=2)+'\n')
    for part in range(2):
        subset=models[part*5:(part+1)*5];sheet=Image.new('RGB',(1500,60+len(subset)*250),'#18202a');dr=ImageDraw.Draw(sheet);dr.text((10,8),'Vanilla / 2x / 4x — front then rear; all final meshes target full AF density',font=font,fill='white')
        for row,model in enumerate(subset):
            r=next(r for r in records if r['model']==model);dr.text((10,50+row*250),r['name'],font=small,fill='white');im=Image.open(out/model/'comparison.png')
            for view,y in enumerate([45,420]):
                for col in range(3):sheet.paste(im.crop((col*450,y,(col+1)*450,y+340)).resize((250,200)),((view*3+col)*250,80+row*250))
        sheet.save(root/('overview-'+str(part+1)+'.png'))
    cards=''.join('<section><h2>'+html.escape(r['name'])+'</h2><img loading="lazy" src="review/'+r['model']+'/comparison.png"><p><a href="review/'+r['model']+'/report.json">Independent geometry report</a></p></section>' for r in records)
    groups=summary['groups'];rows=''.join('<tr><td>'+factor+'</td><td>'+str(g['completedStaticFits'])+'</td><td>'+str(round(g['staticSeconds']['mean'],1))+' s</td><td>'+str(round(g['staticSeconds']['median'],1))+' s</td><td>'+str(round(g['staticSeconds']['maximum'],1))+' s</td></tr>' for factor,g in groups.items())
    (root/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>2x versus 4x first-fit study</title><style>body{background:#18202a;color:#eef2f6;font:16px system-ui;max-width:1400px;margin:auto;padding:24px}img{width:100%}a{color:#8edcfa}td,th{padding:8px 20px;border-bottom:1px solid #536579}section{border-top:1px solid #536579;margin:25px 0}</style><h1>2x versus 4x: all ten first-use fits</h1><p>Whole-surface reduced density reference. Fresh native preparation/analysis/reconstruction every time. Final AF density unchanged. Static fit totals exclude experimental movement, rendering and independent audits. Native game-model output remains unimplemented.</p><table><tr><th>Work resolution</th><th>Completed fits</th><th>Mean</th><th>Median</th><th>Slowest</th></tr>'+rows+'</table>'+cards,encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--wait',action='store_true');a=p.parse_args();root=Path(a.output)
    if a.wait:
        deadline=time.monotonic()+10800
        while True:
            if (root/'stopped.json').exists():raise RuntimeError('Study cancelled; automatic review stopped')
            try:ready=json.loads((root/'summary.json').read_text()).get('completedAttempts')==20
            except (FileNotFoundError,json.JSONDecodeError):ready=False
            if ready:break
            if time.monotonic()>deadline:raise TimeoutError('Study not finished; review not started')
            time.sleep(2)
    review(root)
