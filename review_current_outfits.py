"""Refresh saved outfits through current layer reconstruction and fresh refit stages.

Only the unchanged native preparation/analysis and initial normal solve are
reused. Every downstream stage and comparison image is generated anew.
"""
import argparse,contextlib,gc,html,json,shutil,time,traceback
from pathlib import Path
import numpy as np
import garment_pipeline as stages
from garment_analysis import digest
from garment_binding import bind
from reconstruction_layers import reconstruct_layers
from reconstruct_gear_normals import GearNormalField
from review_garment_batch import proposed_correction,render_case
from garment_deformation import run as deform
from mesh_crossings import crossing_pairs
from reference_surface import areas

CODE=['garment_pipeline.py','garment_binding.py','garment_analysis.py','garment_topology.py',
      'reconstruction_layers.py','garment_deformation.py','supported_panel_guide.py',
      'review_garment_batch.py','review_current_outfits.py']


def initialize(output):
    root=Path(output)
    if root.exists():raise ValueError('Use a new review folder')
    root.mkdir(parents=True)
    policies={'c0201e0649_dwn':'construction-2b.json','c0201e6043_top':'construction-ao-dai-all-drapes.json','c0201e0818_top':'construction-credendum-all-drapes.json'}
    cases=[]
    for old in json.loads(Path('outputs/ten-piece-generic-v2/cases.json').read_text())['cases']:
        if old['model']=='c0201e0694_top':continue
        case=dict(model=old['model'],name=old['name'],base=str(Path(old['folder'])/'run'),folder=str(root/old['model']),config=str(root/old['model']/'config.json'),construction=policies.get(old['model']))
        folder=Path(case['folder']);folder.mkdir();c=json.loads(Path(old['config']).read_text());c['output']=str(folder/'run')
        if case['construction']:c['constructionAnalysis']=case['construction']
        Path(case['config']).write_text(json.dumps(c,indent=2)+'\n');cases.append(case)
    (root/'cases.json').write_text(json.dumps(dict(schema=1,cases=cases,codeHashes={p:digest(p) for p in CODE},scope='Current layer reconstruction, fresh bindings, fresh edge fit/postprocess, reviewed support domains. Shape previews; production correction guards unchanged.'),indent=2)+'\n')


def contacts(position,triangles,skin):
    sf=np.flatnonzero(skin);cf=np.flatnonzero(~skin)
    if not len(sf) or not len(cf):return np.empty((0,2),int)
    hit=crossing_pairs(position[triangles[sf]],position[triangles[cf]])
    if not len(hit):return hit
    paired=np.c_[sf[hit[:,0]],cf[hit[:,1]]]
    shared=np.any(triangles[paired[:,0],:,None]==triangles[paired[:,1],None,:],axis=(1,2))
    return paired[~shared]


def audit(case,final):
    root=Path(case['folder'])/'run';s=np.load(root/'reconstruction/normal-map-reference.npz');p=np.load(final)['position'];t=s['triangles'];analysis=stages.read_analysis(root/'analysis.json');skin=np.zeros(len(t),bool);skin[np.array(analysis['skinFace'],int)]=True
    flat=np.load(root/'prepared/control.npz')['position'];v=s['position'];data={};sets={};npz={}
    cross=lambda q:np.cross(q[t[:,1]]-q[t[:,0]],q[t[:,2]]-q[t[:,0]])
    for name,q in [('original',flat),('reconstruction',v),('currentRefit',p)]:
        pairs=contacts(q,t,skin);sets[name]=set(map(tuple,pairs.tolist()));npz[name+'Pairs']=pairs
        data[name]=dict(skinClothContactPairs=len(pairs),minimumAreaMm2=float(areas(q[t]).min()),collapsedTriangles=int((areas(q[t])<1e-9).sum()))
    for name,reference in [('reconstruction','original'),('currentRefit','reconstruction')]:
        new=sorted(sets[name]-sets[reference]);npz[name+'NewPairs']=np.array(new,int).reshape(-1,2)
        data[name]['newContactPairs']=len(new);data[name]['newContactClothFaces']=len({p[1] for p in new})
    npz['reconstructionNormalTurn']=np.flatnonzero(np.sum(cross(flat)*cross(v),axis=1)<=0)
    bindings=np.load(root/'refit/attachments.npz');uv=bindings['uvBackedVertex']
    uv_error=np.linalg.norm(p[uv]-np.load(root/'refit/mesh.npz')['position'][uv],axis=1)
    data['uvAttachmentMaximumDriftMm']=float(uv_error.max()) if len(uv_error) else 0.
    data['interpretation']='Contact pairs include touching/coplanar cases. New pair IDs are localized review flags, not penetration depths. Same ordered topology in source and both results. Global self-collision and game rendering are outside this shape review.'
    np.savez_compressed(root/'failure-locations.npz',**npz)
    (root/'geometry-review.json').write_text(json.dumps(data,indent=2)+'\n')
    return data


def run_case(case,code_hashes):
    folder=Path(case['folder']);root=folder/'run';base=Path(case['base']);c=json.loads(Path(case['config']).read_text())
    if (folder/'result.json').exists():
        previous=json.loads((folder/'result.json').read_text())
        if previous['status']=='current-preview-complete':return previous
        raise ValueError('Prior attempt exists; inspect before retrying '+case['model'])
    root.mkdir(exist_ok=True)
    source_paths=[base/'prepared/source-reference.npz',base/'prepared/control.npz',base/'analysis.json',base/'reconstruction/normal-map-reference.npz']
    manifest=dict(schema=1,case=case,status='running',codeHashes=code_hashes,inputHashes={str(p):digest(p) for p in source_paths},reusedUnchangedPhases=['native density preparation','feature analysis','PN scaffold','initial actual-normal integration'],completedStages=[],seconds={})
    def stage(name,started):
        manifest['completedStages'].append(name);manifest['seconds'][name]=time.perf_counter()-started
        (root/'run.json').write_text(json.dumps(manifest,indent=2)+'\n');print(case['model'],name,round(manifest['seconds'][name],2),flush=True)
    started=time.perf_counter();current_stage='layer-reconstruction';result=dict(case,status='running');original_guard=stages.safe_correction
    try:
        # This review uses the same explicit shape-preview guard as the earlier
        # ten-piece review. No production acceptance function is changed.
        stages.safe_correction=proposed_correction
        prepared=root/'prepared';prepared.mkdir()
        for name in ['source-reference.npz','control.npz']:shutil.copy2(base/'prepared'/name,prepared/name)
        shutil.copy2(base/'analysis.json',root/'analysis.json');a=stages.read_analysis(root/'analysis.json')
        reconstruction=root/'reconstruction';reconstruction.mkdir();s=dict(np.load(source_paths[-1]));stages.validate_analysis_mesh(s,a)
        field=GearNormalField(s,c['snapshot'],c['assets']);tick=time.perf_counter()
        g,layer_report=reconstruct_layers(s,np.load(prepared/'control.npz')['position'],a,field,reconstruction)
        reference=reconstruction/'normal-map-reference.npz';np.savez_compressed(reference,**g)
        (reconstruction/'layer-report.json').write_text(json.dumps(layer_report,indent=2)+'\n');del g,s,field;gc.collect();stage('current-layer-reconstruction',tick)
        current_stage='binding';tick=time.perf_counter();b,report=bind(np.load(reference),a,np.load(c['bodyAtlas']),c.get('skinUvConvention','identity'),c.get('bodyRegion'))
        bindings=root/'bindings';bindings.mkdir();np.savez_compressed(bindings/'bindings.npz',**b);report['inputHashes']={str(p):digest(p) for p in [reference,root/'analysis.json',c['bodyAtlas']]};(bindings/'report.json').write_text(json.dumps(report,indent=2)+'\n');del b;gc.collect();stage('fresh-bindings',tick)
        current_stage='refit';tick=time.perf_counter();stages.refit(reference,bindings/'bindings.npz',root/'analysis.json',root/'refit',bindings/'bindings.npz');stage('fresh-refit',tick)
        current_stage='postprocess';tick=time.perf_counter();stages.postprocess(root/'refit/mesh.npz',reference,root/'refit/attachments.npz',root/'analysis.json',root/'postprocess');stage('fresh-postprocess',tick)
        final=root/'postprocess/mesh.npz'
        if case.get('construction'):
            current_stage='support-deformation';tick=time.perf_counter();deform(reference,final,root/'refit/attachments.npz',root/'analysis.json',case['construction'],root/'deformation');final=root/'deformation/mesh.npz';stage('current-support-deformation',tick)
        current_stage='audit';tick=time.perf_counter();result['geometryReview']=audit(case,final);stage('geometry-review',tick)
        current_stage='render';tick=time.perf_counter();render_case(dict(case,finalMesh=str(final),skipContactRow=True,reviewCaption=case['name']+' — CURRENT layer solve + fresh refit'+(' + support routing' if case.get('construction') else '')));stage('fresh-render',tick)
        assert all(digest(p)==sha for p,sha in manifest['inputHashes'].items())
        manifest.update(status='current_shape_preview',finalMesh=str(final),geometryAccepted=False)
        result.update(status='current-preview-complete',finalMesh=str(final),layerReport=layer_report,seconds=time.perf_counter()-started)
    except Exception as e:
        result.update(status='failed-current-stage',failedStage=current_stage,error=str(e),traceback=traceback.format_exc(),seconds=time.perf_counter()-started)
        manifest.update(status='failed-current-stage',failedStage=current_stage,error=str(e))
        print(case['model'],'FAILED',current_stage,str(e),flush=True)
    finally:stages.safe_correction=original_guard
    (root/'run.json').write_text(json.dumps(manifest,indent=2)+'\n');(folder/'result.json').write_text(json.dumps(result,indent=2)+'\n');gc.collect();return result


def gallery(root):
    root=Path(root);manifest=json.loads((root/'cases.json').read_text());rows=[];cards=[]
    observations=json.loads((root/'observations.json').read_text()) if (root/'observations.json').exists() else {}
    for case in manifest['cases']:
        path=Path(case['folder'])/'result.json';row=json.loads(path.read_text()) if path.exists() else dict(case,status='pending');rows.append(row)
        image=Path(case['folder'])/'shape-comparison.png';rel=Path(case['folder']).relative_to(root).as_posix()
        if not image.exists():image=Path(case['folder'])/'rejected-current-reconstruction.png'
        notes=''.join('<p>'+html.escape(note)+'</p>' for note in observations.get(case['model'],[]))
        cards.append('<section><h2>'+html.escape(case['name'])+'</h2><p>'+html.escape(row['status'])+'</p>'+notes+('<a href="'+rel+'/'+image.name+'"><img src="'+rel+'/'+image.name+'"></a>' if image.exists() else '<pre>'+html.escape(row.get('error','Running / pending'))+'</pre>')+'<a href="'+rel+'/result.json">Run report</a></section>')
    (root/'batch-report.json').write_text(json.dumps(rows,indent=2)+'\n')
    (root/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Current nine-outfit review</title><style>body{background:#18202a;color:#edf2f7;font:16px system-ui;max-width:1550px;margin:auto;padding:20px}a{color:#8edcfa}img{width:100%}section{margin:32px 0;border-top:1px solid #536070}pre{white-space:pre-wrap}</style><h1>Current nine-outfit review</h1><p>Original with normal map → current coupled reconstruction → fresh AF shape preview. Old density preparation and initial normal solve are unchanged cached inputs. Layer constraints, bindings, refit, postprocess, applicable support routing and every image were regenerated. Failed stages remain explicit; no old render is substituted. These are shape previews, not accepted custom fits.</p>'+''.join(cards),encoding='utf-8')
    return rows


if __name__=='__main__':
    raise SystemExit('Archived partial-pipeline runner. Use review_latest_ten.py for fresh analysis-driven reconstruction and refit of every outfit.')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--initialize',action='store_true');p.add_argument('--only',nargs='*');p.add_argument('--gallery',action='store_true');a=p.parse_args()
    if a.initialize:initialize(a.output)
    elif a.gallery:gallery(a.output)
    else:
        manifest=json.loads((Path(a.output)/'cases.json').read_text())
        for case in manifest['cases']:
            if a.only and case['model'] not in a.only:continue
            with (Path(case['folder'])/'current-pipeline.log').open('a',encoding='utf-8') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                result=run_case(case,{p:digest(p) for p in CODE})
            print(case['name'],result['status'],round(result['seconds'],1),result.get('error',''),flush=True)
