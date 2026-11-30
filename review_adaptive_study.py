"""Review final static meshes only after the adaptive timed batch finishes."""
import argparse
import json
import time
from pathlib import Path


def overviews(root, records):
    from PIL import Image,ImageDraw,ImageFont
    root=Path(root)
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',17)
    small=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',14)
    for page in range(2):
        subset=records[page*5:(page+1)*5]
        sheet=Image.new('RGB',(2000,70+250*len(subset)),'#18202a')
        draw=ImageDraw.Draw(sheet)
        draw.text((10,8),'Front: Vanilla / Uniform 2x / Uniform 4x / Adaptive     |     Rear: same order',font=font,fill='white')
        for row,record in enumerate(subset):
            high=any('reduction failed' in k for k in record['geometry'])
            failed=record.get('status')=='static-fit-failed'
            label='High fit / reduction failed' if high else 'No AF fit' if failed else 'Final AF-density mesh'
            draw.text((10,45+250*row),record['name']+' — adaptive: '+label,font=font,fill='white')
            source_image=Image.open(root/'review'/record['model']/'comparison.png')
            for view,y in enumerate([45,420]):
                for col in range(4):
                    crop=source_image.crop((450*col,y,450*(col+1),y+340)).resize((250,189))
                    sheet.paste(crop,((4*view+col)*250,75+250*row))
                x=(4*view+3)*250
                if failed and not high:draw.text((x+65,150+250*row),'No AF fit',font=font,fill='#ffb0a0')
                draw.text((x+8,266+250*row),label,font=small,fill='#ffcf9c' if failed else '#9ddfeb')
        sheet.save(root/f'overview-{page+1}.png')


def review(root):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from garment_analysis import digest
    from garment_simplification import surface_distances, stats
    from reconstruct_gear_normals import GearNormalField
    from render_garment_materials import calibration,material_frames,MaterialSampler
    from render_density_reduction import reduced_sampler, wireframe
    from reference_surface import unit, areas
    from review_garment_batch import bounds_for
    from surface_diagnostics import raster
    from mesh_crossings import crossing_pairs

    root = Path(root)
    study = json.loads((root/'study.json').read_text())
    baseline = Path(study['baseline'])
    from run_density_study import statistics_
    baseline_summary = json.loads((baseline/'summary.json').read_text())
    performance = []
    for job in study['jobs']:
        case = Path(job['folder'])
        result = json.loads((case/'result.json').read_text())
        log = (case/'pipeline.log').read_text(errors='replace')
        import re
        retries = re.findall(r'vector orientation refinement (\d+) faces (\d+)', log)
        performance.append(dict(model=job['model'],name=job['name'],status=result['status'],
            staticSeconds=result.get('staticWallSeconds'),totalAttemptSeconds=result['totalWallSeconds'],
            failedStaticAttemptSeconds=result['totalWallSeconds'] if result.get('staticWallSeconds') is None else None,
            movementSeconds=result['timings'].get('movement-conversion',{}).get('wallSeconds'),
            error=result.get('error'),movementError=result.get('movementError'),timings=result['timings'],
            vectorOrientationRetryEvents=len(retries),maximumRetryFaceCount=max((int(n) for _,n in retries),default=0),
            uniform={str(b['factor'])+'x':dict(staticSeconds=b['staticWallSeconds'],workingTriangles=b['workingTriangles'])
                     for b in baseline_summary['rows'] if b['model']==job['model']}))
    common=[r for r in performance if r['staticSeconds'] is not None]
    comparison=dict(cases=performance,completedStaticFits=len(common),
        sameSuccessfulOutfits={label:statistics_([r['staticSeconds'] if label=='adaptive' else r['uniform'][label]['staticSeconds'] for r in common])
                               for label in ['2x','4x','adaptive']},
        allAttemptSeconds=statistics_([r['totalAttemptSeconds'] for r in performance]),
        attemptSecondsByMethod={**{'uniform'+str(factor)+'x':statistics_([r['totalAttemptWallSeconds'] for r in baseline_summary['rows'] if r['factor']==factor]) for factor in [2,4]},
                                'adaptive':statistics_([r['totalAttemptSeconds'] for r in performance])},
        scope='Successful-static timing comparison uses the SAME outfit subset in each column. Failed static attempts are listed separately and retained in all-attempt duration, which also includes separate movement attempts. It is not usable-fit runtime. Retry event counts come from logs and include all stages.')
    (root/'performance-comparison.json').write_text(json.dumps(comparison,indent=2))
    out = root/'review'
    out.mkdir(exist_ok=False)
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 17)
    records = []
    for job in study['jobs']:
        model = job['model']
        folder = out/model
        folder.mkdir()
        outcome = json.loads((Path(job['folder'])/'result.json').read_text())
        cfg = json.loads((Path(job['folder'])/'config.json').read_text())
        source = np.load(Path(job['folder'])/'geometry/prepared/source-reference.npz')
        field = GearNormalField(source, cfg['snapshot'], cfg['assets'])
        signs = calibration(source, field)
        analysis = json.loads((Path(job['folder'])/'geometry/analysis.json').read_text())
        native_skin = np.array([analysis['materialRoles'][str(m)]['role']=='skin' for m in source['sourceMaterial']])
        native = dict(position=source['sourcePosition'].reshape(-1,3),
                      triangles=np.arange(source['sourcePosition'].size//3).reshape(-1,3))
        datasets = [('Vanilla', native, field.sample, native_skin)]
        input_hashes = {}
        for label, case in [('Uniform 2x',baseline/'2x/new'/model), ('Uniform 4x',baseline/'4x/new'/model), ('Adaptive',Path(job['folder']))]:
            result = json.loads((case/'result.json').read_text())
            if not result.get('staticMesh'):
                if label!='Adaptive':raise ValueError('No baseline static mesh: '+str(case))
                if result.get('finalHighMesh'):
                    mesh=dict(np.load(result['finalHighMesh']))
                    high=np.load(case/'geometry/reconstruction/normal-map-reference.npz')
                    frames,_=material_frames(mesh['position'],mesh['triangles'],high,field,signs)
                    sampler=MaterialSampler(high,field,frames)
                    material=high['sourceMaterial'][high['sourceFace']]
                    skin=np.array([analysis['materialRoles'][str(m)]['role']=='skin' for m in material])
                    datasets.append(('Adaptive high / reduction failed',mesh,sampler.sample,skin))
                    input_hashes[result['finalHighMesh']]=digest(result['finalHighMesh'])
                else:
                    datasets.append(('Adaptive / fit failed',None,None,None))
                continue
            low = dict(np.load(result['staticMesh']))
            high = np.load(case/'geometry/reconstruction/normal-map-reference.npz')
            parent, bc = high['sourceFace'], high['sourceBarycentric']
            frames = tuple(unit(np.einsum('fci,fij->fcj',bc,getattr(field,k)[parent])) for k in ['n','t','b'])
            sampler, _ = reduced_sampler(low,high,field,frames,signs)
            skin = np.array([analysis['materialRoles'][str(m)]['role']=='skin' for m in low['material']])
            datasets.append((label,low,sampler.sample,skin))
            input_hashes[result['staticMesh']] = digest(result['staticMesh'])
            high.close()
        image = Image.new('RGB',(1800,1210),'#18202a')
        wire_image = Image.new('RGB',(1350,1210),'#18202a')
        points = np.concatenate([d['position'] for _,d,_,_ in datasets if d is not None])
        record = dict(model=model,name=job['name'],geometry={},differencesToAdaptive={},inputHashes=input_hashes,
            status='static-fit-failed' if not outcome.get('staticMesh') else 'static-candidate',error=outcome.get('error'),
            reductionDiagnostics=dict(history=outcome.get('reductionHistory'),
                novelOrientationFlagFaces=outcome.get('reduction',{}).get('novelOrientationFlagFaces',[]),
                sampledAudit=outcome.get('reductionAudit'),
                interpretation='Flags compare face normals with interpolated smooth normals; inspect before classifying as visible defects.'))
        for col,(label,mesh,sampler,skin) in enumerate(datasets):
            if mesh is None:
                for row in range(3):
                    ImageDraw.Draw(image).text((450*col+8,12+375*row),label,font=font,fill='#ffb0a0')
                    ImageDraw.Draw(wire_image).text((450*(col-1)+8,12+375*row),label,font=font,fill='#ffb0a0')
                continue
            tri = mesh['position'][mesh['triangles']]
            colors = np.where(skin[:,None],[111,173,195],[220,180,115])
            sf,cf = np.flatnonzero(skin),np.flatnonzero(~skin)
            pairs = np.empty((0,2),int)
            if len(sf) and len(cf):
                a,b = tri[sf],tri[cf]
                a=a.mean(1)[:,None]+.99999*(a-a.mean(1)[:,None])
                b=b.mean(1)[:,None]+.99999*(b-b.mean(1)[:,None])
                pairs=crossing_pairs(a,b)
            ar=areas(tri)
            record['geometry'][label]=dict(triangles=len(tri),collapsedTriangles=int((ar<1e-9).sum()),
                properSkinClothCrossingPairs=len(pairs),
                crossingSkinAreaMm2=float(ar[sf[np.unique(pairs[:,0])]].sum()) if len(pairs) else 0.,
                crossingClothAreaMm2=float(ar[cf[np.unique(pairs[:,1])]].sum()) if len(pairs) else 0.)
            for row,view in enumerate(['front','back','side']):
                bounds=bounds_for(points,view)
                if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
                layer,pixels,bary=raster(tri,view,bounds,(450,340),normal_sampler=sampler,face_colors=colors,tight_bounds=True)
                image.paste(layer,(450*col,45+375*row))
                ImageDraw.Draw(image).text((450*col+8,12+375*row),view.title()+' / '+label,font=font,fill='white')
                if col:
                    wire_image.paste(wireframe(layer,tri,view,bounds,pixels,bary),(450*(col-1),45+375*row))
                    ImageDraw.Draw(wire_image).text((450*(col-1)+8,12+375*row),view.title()+' / '+label,font=font,fill='white')
        adaptive=datasets[-1][1]
        if adaptive is not None:
            if 'material' not in adaptive:
                h=np.load(Path(job['folder'])/'geometry/reconstruction/normal-map-reference.npz')
                adaptive['material']=h['sourceMaterial'][h['sourceFace']]
                adaptive['sourcePart']=h['sourceMesh'][h['sourceFace']]
            ak=np.c_[adaptive['material'],adaptive['sourcePart']]
            aq=adaptive['position'][adaptive['triangles']]
        for label,mesh,_,_ in (datasets[1:3] if adaptive is not None else []):
            keys=np.c_[mesh['material'],mesh['sourcePart']]
            q=mesh['position'][mesh['triangles']]
            regions=[]
            for key in np.unique(keys,axis=0):
                ia=np.flatnonzero(np.all(keys==key,axis=1));ib=np.flatnonzero(np.all(ak==key,axis=1))
                if not len(ib):raise ValueError('Adaptive mesh lost a material/part domain')
                budget=max(10,round(3000*len(ia)/len(q)))
                sa=ia[np.unique(np.linspace(0,len(ia)-1,min(len(ia),budget),dtype=int))]
                sb=ib[np.unique(np.linspace(0,len(ib)-1,min(len(ib),budget),dtype=int))]
                regions.append(dict(material=int(key[0]),sourcePart=int(key[1]),
                    uniformToAdaptiveMm=stats(surface_distances(q[sa].mean(1),aq[ib])),
                    adaptiveToUniformMm=stats(surface_distances(aq[sb].mean(1),q[ia]))))
            record['differencesToAdaptive'][label]=regions
        for target,name in [(image,'comparison.png'),(wire_image,'wireframe.png')]:
            draw=ImageDraw.Draw(target)
            draw.text((10,1157),job['name']+' / final static meshes; original normal maps ON',font=font,fill='white')
            draw.text((10,1185),'Matched diagnostic cameras/light. Crossing flags and sampled distances require visual review.',font=font,fill='white')
            target.save(folder/name)
        recon_data=[('Vanilla',native,field.sample,native_skin)]
        for label,case in [('Uniform 4x reconstruction',baseline/'4x/new'/model),('Adaptive reconstruction',Path(job['folder']))]:
            run_manifest=json.loads((case/'geometry/run.json').read_text())
            path=case/'geometry/reconstruction/normal-map-reference.npz'
            complete='reconstruct' in run_manifest['completedStages']
            if not path.exists():
                recon_data.append((label+' / incomplete',None,None,None))
                continue
            if not complete:
                label='Adaptive raw / separation failed'
                record['partialReconstructionShown']=True
            high=dict(np.load(path))
            frames,_=material_frames(high['position'],high['triangles'],high,field,signs)
            sampler=MaterialSampler(high,field,frames)
            mat=high['sourceMaterial'][high['sourceFace']]
            sk=np.array([analysis['materialRoles'][str(m)]['role']=='skin' for m in mat])
            recon_data.append((label,high,sampler.sample,sk))
        recon_image=Image.new('RGB',(1350,1210),'#18202a')
        recon_points=np.concatenate([d['position'] for _,d,_,_ in recon_data if d is not None])
        for col,(label,mesh,sampler,skin) in enumerate(recon_data):
            for row,view in enumerate(['front','back','side']):
                ImageDraw.Draw(recon_image).text((450*col+8,12+375*row),view.title()+' / '+label,font=font,fill='white')
                if mesh is None:continue
                bounds=bounds_for(recon_points,view)
                if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
                layer,_,_=raster(mesh['position'][mesh['triangles']],view,bounds,(450,340),normal_sampler=sampler,
                    face_colors=np.where(skin[:,None],[111,173,195],[220,180,115]),tight_bounds=True)
                recon_image.paste(layer,(450*col,45+375*row))
        ImageDraw.Draw(recon_image).text((10,1157),job['name']+' / vanilla-space reconstruction only',font=font,fill='white')
        ImageDraw.Draw(recon_image).text((10,1185),'Original normal maps ON. Separate from final AF fit and movement results.',font=font,fill='white')
        recon_image.save(folder/'reconstruction.png')
        (folder/'report.json').write_text(json.dumps(record,indent=2))
        records.append(record)
        source.close()
        print('REVIEW',model,flush=True)
    (root/'quality-summary.json').write_text(json.dumps(dict(cases=records,
        scope='Static mapped renders, sampled nearest-surface distances within material/native-part domains, and shrunken-triangle skin/cloth crossings. Counts depend on triangulation; not penetration depth or animation acceptance.'),indent=2))
    overviews(root,records)
    import html
    timing_rows=''.join('<tr><td>'+html.escape(r['name'])+'</td><td>'+f"{r['uniform']['2x']['staticSeconds']:.1f} s"+'</td><td>'+f"{r['uniform']['4x']['staticSeconds']:.1f} s"+'</td><td>'+(f"{r['staticSeconds']:.1f} s" if r['staticSeconds'] is not None else 'FAILED')+'</td><td>'+f"{r['totalAttemptSeconds']:.1f} s"+'</td></tr>' for r in performance)
    timing_table='<table><tr><th>Outfit</th><th>Uniform 2x static</th><th>Uniform 4x static</th><th>Adaptive static</th><th>Adaptive whole attempt</th></tr>'+timing_rows+'</table><p>Whole attempt includes movement attempts or elapsed time before failure. It is not usable-fit generation time.</p>'
    cards=''.join('<section><h2>'+html.escape(r['name'])+'</h2>'+('<p>'+html.escape(str(r.get('error')))+'</p>' if r.get('status')=='static-fit-failed' else '')+'<img loading="lazy" src="review/'+r['model']+'/comparison.png"><p><a href="review/'+r['model']+'/reconstruction.png">Reconstruction comparison</a> · <a href="review/'+r['model']+'/wireframe.png">Wireframe</a> · <a href="review/'+r['model']+'/report.json">Geometry report</a></p></section>' for r in records)
    (root/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Adaptive density study</title><style>body{background:#18202a;color:white;font:17px system-ui;padding:24px}img{width:100%}a{color:#8edcfa}section{border-top:1px solid #536579;margin:25px 0}td,th{padding:8px 15px;border-bottom:1px solid #536579;text-align:left}</style><h1>Vanilla / Uniform 2x / Uniform 4x / Adaptive</h1><p>All ten fresh fits; original material normal maps, matched static cameras.</p>'+timing_table+'<a href="performance-comparison.json">Detailed performance comparison</a>'+cards,encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True)
    p.add_argument('--wait',action='store_true')
    a=p.parse_args();root=Path(a.output)
    if a.wait:
        deadline=time.monotonic()+14400
        while True:
            try:ready=json.loads((root/'summary.json').read_text()).get('completedAttempts')==10
            except (OSError,ValueError):ready=False
            if ready:break
            if time.monotonic()>deadline:raise TimeoutError('Adaptive batch did not finish')
            time.sleep(2)
    review(root)
