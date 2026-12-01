"""Shape-first offline batch review; explicit previews, never accepted fits.

Uses the production stage calculations but records full proposed corrections
instead of vetoing previews on incomplete geometric constraints. The production
guard is restored afterward and existing reference runs are never modified.
"""
import argparse,contextlib,html,json,time,traceback
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import garment_pipeline as stages
import run_garment_pipeline as pipeline
from garment_analysis import digest
from reconstruct_gear_normals import GearNormalField
from clean_reference import normals
from mesh_crossings import crossing_pairs
from surface_diagnostics import raster,camera


def proposed_correction(before,t,correction,max_move=2.,check_intersections=False):
    maximum=float(np.linalg.norm(correction,axis=1).max());alpha=min(1.,max_move/max(maximum,1e-12));q=before+alpha*correction
    n=np.cross(before[t[:,1]]-before[t[:,0]],before[t[:,2]]-before[t[:,0]]);new=np.cross(q[t[:,1]]-q[t[:,0]],q[t[:,2]]-q[t[:,0]])
    bad=(np.sum(n*new,axis=1)<=0)|(np.linalg.norm(new,axis=1)<1e-9)
    pairs=crossing_pairs(q[t],q[t],self_faces=t) if check_intersections else None
    report=dict(fraction=alpha,reversedOrCollapsed=int(bad.sum()),intersections=None if pairs is None else len(pairs),intersectionAuditDeferred=pairs is None,shapePreviewOnly=True,geometryAccepted=False)
    print('SHAPE PREVIEW',json.dumps(report),flush=True)
    return q,[report]


def bounds_for(points,view):
    h,v,*_=camera(view);low=points[:,[h,v]].min(0);high=points[:,[h,v]].max(0);pad=np.maximum((high-low)*.04,3.)
    return low[0]-pad[0],high[0]+pad[0],low[1]-pad[1],high[1]+pad[1]


def render_case(case):
    folder=Path(case['folder']);run=folder/'run';config=json.loads(Path(case['config']).read_text());source=np.load(run/'prepared/source-reference.npz');ref=np.load(run/'reconstruction/normal-map-reference.npz');analysis=json.loads((run/'analysis.json').read_text());t=ref['triangles']
    finished=Path(case['finalMesh']) if case.get('finalMesh') else run/'postprocess/mesh.npz';fitted=np.load(finished if finished.exists() else run/'refit/mesh.npz');p=fitted['position'];base=ref['position'];material=source['sourceMaterial'];palette=np.array([[111,173,195],[220,180,115],[133,151,187],[165,137,165],[160,178,132]])
    mids=sorted(set(map(int,material)));colors={mid:palette[1+(i%4)].copy() for i,mid in enumerate(mids)}
    for mid in mids:
        if analysis['materialRoles'][str(mid)]['role']=='skin':colors[mid]=palette[0]
    native_colors=np.array([colors[int(mid)] for mid in material]);ref_colors=native_colors[ref['sourceFace']];field=GearNormalField(source,config['snapshot'],config['assets']);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20)
    im=Image.new('RGB',(1500,1200),'#18202a');draw=ImageDraw.Draw(im)
    points=np.r_[base,p,source['sourcePosition'].reshape(-1,3)]
    for row,view in enumerate(['front','back','side']):
        bounds=bounds_for(points,view)
        columns=[('Vanilla + normal map',source['sourcePosition'],None,field.sample,native_colors),('Reconstructed vanilla',base[t],normals(base,t)[t],None,ref_colors),('AF shape preview',p[t],normals(p,t)[t],None,ref_colors)]
        for col,(title,tri,n,sampler,color) in enumerate(columns):
            layer,_,_=raster(tri,view,bounds,(500,340),vertex_normals=n,normal_sampler=sampler,face_colors=color,tight_bounds=True);im.paste(layer,(500*col,50+row*375));draw.text((500*col+10,20+row*375),view.title()+' / '+title,font=font,fill='white')
    draw.text((10,1155),case.get('reviewCaption',case['name']+' — shape preview; constraints not cleared.'),font=font,fill='white');im.save(folder/'shape-comparison.png')
    if case.get('skipContactRow'):return
    # Compact native/AF front/rear row for a ten-piece contact sheet.
    sheet=Image.new('RGB',(1440,330),'#18202a');draw=ImageDraw.Draw(sheet)
    for col,(title,view,tri,n,sampler,c) in enumerate([
        ('Vanilla front','front',source['sourcePosition'],None,field.sample,native_colors),('AF preview front','front',p[t],normals(p,t)[t],None,ref_colors),('Vanilla rear','back',source['sourcePosition'],None,field.sample,native_colors),('AF preview rear','back',p[t],normals(p,t)[t],None,ref_colors)]):
        bounds=bounds_for(points,view);layer,_,_=raster(tri,view,bounds,(360,275),vertex_normals=n,normal_sampler=sampler,face_colors=c,tight_bounds=True);sheet.paste(layer,(col*360,40));draw.text((col*360+8,7),title,font=font,fill='white')
    sheet.save(folder/'contact-row.png')


def gallery(root,rows):
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',22);cards=[]
    observations=json.loads((root/'shape-observations.json').read_text()) if (root/'shape-observations.json').exists() else {}
    for row in rows:
        relative=Path(row['folder']).relative_to(root).as_posix();status=row['status'];name=html.escape(row['name'])
        image=Path(row['folder'])/'shape-comparison.png'
        notes=''.join('<p>'+html.escape(note)+'</p>' for note in observations.get(row['model'],[]))
        cards.append('<section><h2>'+name+'</h2><p>'+html.escape(status)+' · '+str(round(row.get('seconds',0),1))+' s (worker attempt; resumed preprocessing excluded)</p>'+notes+('<a href="'+relative+'/shape-comparison.png"><img loading="lazy" src="'+relative+'/shape-comparison.png"></a>' if image.exists() else '<pre>'+html.escape(row.get('error','No image'))+'</pre>')+'<a href="'+relative+'/result.json">Report</a> · <a href="'+relative+'/run/postprocess/garment.obj">Preview OBJ</a></section>')
    doc='<!doctype html><meta charset="utf-8"><title>Ten-piece AF shape review</title><style>body{background:#18202a;color:#edf2f7;font:16px system-ui;max-width:1550px;margin:30px auto;padding:20px}a{color:#8edcfa}img{width:100%;height:auto}section{margin:35px 0;border-top:1px solid #536070}pre{white-space:pre-wrap}</style><h1>Ten-piece AF shape review</h1><p>Original vanilla with normal maps → reconstructed vanilla → AF shape preview. Matched camera and light. Diagnostic material colors; alpha textures are not applied. Geometry warnings are recorded without declaring finished fits. Previous results remain unchanged.</p>'+''.join(cards)
    (root/'index.html').write_text(doc,encoding='utf-8')
    for part in range(2):
        subset=rows[part*5:(part+1)*5];im=Image.new('RGB',(1440,len(subset)*380+50),'#18202a');draw=ImageDraw.Draw(im);draw.text((12,8),'Ten-piece shape review — original vanilla / proposed AF; constraints not cleared',font=font,fill='white')
        for i,row in enumerate(subset):
            y=50+i*380;draw.text((12,y),row['name'],font=font,fill='white');image=Path(row['folder'])/'contact-row.png'
            if image.exists():im.paste(Image.open(image),(0,y+35))
            else:draw.text((12,y+50),row.get('error','No preview'),font=font,fill='#ffb2a8')
        im.save(root/('contact-sheet-'+str(part+1)+'.png'))


def resume_bound_preview(config_path):
    """Reuse completed reconstruction/binding after an interrupted preview."""
    c=json.loads(Path(config_path).read_text());root=Path(c['output']);manifest=json.loads((root/'run.json').read_text())
    if manifest['configSha256']!=digest(config_path):raise ValueError('Resume configuration differs')
    if 'bind' not in manifest['completedStages']:raise ValueError('Resume currently requires completed body binding')
    reference=root/'reconstruction/normal-map-reference.npz';analysis=root/'analysis.json';binding=root/'bindings/bindings.npz'
    for name in ['refit','postprocess']:
        folder=root/name
        if (folder/'mesh.npz').exists():continue
        if folder.exists():
            # Preserve incomplete files and verify both move targets remain
            # inside this run folder before the native rename operation.
            destination=root/(name+'-interrupted-'+str(time.time_ns()))
            if not folder.resolve().is_relative_to(root.resolve()) or not destination.resolve().is_relative_to(root.resolve()):raise ValueError('Invalid resume directory')
            folder.rename(destination)
        if name=='refit':stages.refit(reference,binding,analysis,folder,binding)
        else:stages.postprocess(root/'refit/mesh.npz',reference,root/'refit/attachments.npz',analysis,folder)
        if name not in manifest['completedStages']:manifest['completedStages'].append(name)
        (root/'run.json').write_text(json.dumps(manifest,indent=2)+'\n')
    manifest['artifacts']={p.relative_to(root).as_posix():digest(p) for p in root.rglob('*') if p.is_file() and p.name!='run.json'}
    return manifest


def run_batch(manifest_path,only=None):
    manifest_path=Path(manifest_path);root=manifest_path.parent;cases=json.loads(manifest_path.read_text())['cases'];rows=[]
    for case in cases:
        folder=Path(case['folder']);report=folder/'result.json'
        if report.exists():
            previous=json.loads(report.read_text())
            # Explicit --only workers may own pre-reserved cases. Other
            # workers treat the reservation as a skip, avoiding duplicate runs.
            if not (only and case['model'] in only and previous['status']=='reserved-for-review-worker'):
                rows.append(previous);continue
        if only and case['model'] not in only:continue
        result=dict(case,status='running');started=time.perf_counter();original=stages.safe_correction
        try:
            with (folder/'pipeline.log').open('a',encoding='utf-8') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                stages.safe_correction=proposed_correction
                c=json.loads(Path(case['config']).read_text());run_root=Path(c['output'])
                result['resumed']=run_root.exists();result['secondsScope']='This worker attempt; previously completed preprocessing excluded on resume'
                run=resume_bound_preview(case['config']) if run_root.exists() else pipeline.run(case['config'])
                run['status']='shape_preview_only';run['geometryAccepted']=False
                (folder/'run/run.json').write_text(json.dumps(run,indent=2)+'\n')
                render_case(case)
            result['status']='shape-preview-complete';result['analysis']=json.loads((folder/'run/analysis.json').read_text())['summary'];result['geometryWarnings']={stage:json.loads((folder/'run'/stage/'report.json').read_text())['lineSearch'] for stage in ['refit','postprocess']}
        except Exception as e:
            result['status']='failed-stage';result['error']=str(e);result['traceback']=traceback.format_exc()
        finally:stages.safe_correction=original
        result['seconds']=time.perf_counter()-started;report.write_text(json.dumps(result,indent=2)+'\n');rows.append(result)
        print(case['model'],result['status'],round(result['seconds'],1),result.get('error',''),flush=True)
        (root/'batch-report.json').write_text(json.dumps(rows,indent=2)+'\n');gallery(root,rows)
    (root/'batch-report.json').write_text(json.dumps(rows,indent=2)+'\n')
    gallery(root,rows);return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True);p.add_argument('--only',nargs='+');a=p.parse_args();run_batch(a.manifest,a.only)
