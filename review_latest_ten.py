"""Fresh ten-outfit review of the current shared reconstruction/refit pipeline."""
import argparse,contextlib,gc,html,json,shutil,time,traceback
from pathlib import Path
import numpy as np
import garment_pipeline as stages
from garment_analysis import analyze,save_analysis,digest
from garment_construction_controls import construction_controls
from garment_automatic_construction import build_policy
from garment_binding import bind
from garment_deformation import run as deform
from review_garment_batch import proposed_correction
from render_garment_materials import render_case
from review_current_outfits import audit

CODE=['review_latest_ten.py','garment_analysis.py','garment_construction_controls.py','garment_automatic_construction.py','garment_free_rims.py','garment_pipeline.py','garment_geometry.py','garment_topology.py','garment_binding.py','garment_deformation.py','supported_panel_guide.py','transfer_support_analysis.py','reference_surface.py','reconstruct_normal_map.py','reconstruct_gear_normals.py','reconstruction_layers.py','reconstruction_layer_vector.py','reconstruction_boundary_curves.py','normal_field.py','clean_reference.py','review_garment_batch.py','review_current_outfits.py','render_garment_materials.py','compare_rebuilt_material_normals.py','surface_diagnostics.py','run_garment_pipeline.py']


CODE.append('garment_transfer_clearance.py')
CODE.append('garment_body_field.py')


def construction_source(case):
    source_hash=str(np.load(Path(case['folder'])/'run/prepared/source-reference.npz')['sourceModelHash']);preferred=Path(case['parents']).parent/'summary.json'
    candidates=([preferred] if preferred.exists() else [])+list(Path('../.work').glob('*/compiled/'+case['model']+'/summary.json'))
    for path in candidates:
        if json.loads(path.read_text()).get('sourceHash')==source_hash:
            return dict(compiled=str(path.parent),parts='../.work/garment-source/construction-review/'+case['model']+'-summary.json')
    raise ValueError('No source-hash-matched construction analysis for '+case['model'])


def initialize(output,analysis_batch=None):
    root=Path(output)
    if root.exists():raise ValueError('Use a new output directory')
    root.mkdir(parents=True);code=root/'code';code.mkdir()
    for name in CODE:shutil.copy2(name,code/name)
    cases=[]
    previous=Path(analysis_batch or 'outputs/ten-piece-generic-v2')
    for old in json.loads((previous/'cases.json').read_text())['cases']:
        folder=root/old['model'];folder.mkdir();c=json.loads(Path(old['config']).read_text());c['output']=str(folder/'run');c['reconstructionNormalInput']='neutral'
        if not analysis_batch:c.pop('constructionAnalysis',None);c['constructionSource']=construction_source(old)
        path=folder/'config.json';path.write_text(json.dumps(c,indent=2)+'\n');cases.append(dict(model=old['model'],name=old['name'],base=str(Path(old['folder'])/'run'),folder=str(folder),config=str(path),construction='automatic-source-analysis'))
        if analysis_batch:cases[-1]['analysisSource']=str(Path(old['folder'])/'run/analysis.json');cases[-1]['construction']='saved-source-analysis'
    assert len(cases)==10
    (root/'cases.json').write_text(json.dumps(dict(schema=1,cases=cases,analysisBatch=analysis_batch,codeHashes={p:digest(p) for p in CODE},scope='Native preparation reused; '+('saved analysis and constraints reused byte-for-byte. ' if analysis_batch else 'fresh analysis. ')+'Fresh neutral reconstruction, separation, bindings, refit, cleanup, support routing and renders with original normal maps for all ten. Same shape-preview correction policy; production guards unchanged.'),indent=2)+'\n')


def run_case(case,hashes):
    folder=Path(case['folder']);root=folder/'run';base=Path(case['base']);c=json.loads(Path(case['config']).read_text());result=dict(case,status='running');tick0=time.perf_counter()
    if (folder/'result.json').exists():raise ValueError('Existing attempt must remain immutable')
    assert all(digest(p)==h for p,h in hashes.items()),'Code changed since batch initialization'
    root.mkdir();inputs=[base/'prepared/source-reference.npz',base/'prepared/control.npz']
    if case.get('analysisSource'):inputs+=[Path(case['analysisSource']),Path(c['constructionAnalysis'])]
    manifest=dict(status='running',codeHashes=hashes,inputHashes={str(p):digest(p) for p in inputs},reusedUnchangedPhases=['native density preparation','saved garment analysis and construction constraints'] if case.get('analysisSource') else ['native density preparation only'],completedStages=[],seconds={},shapePreview=True)
    def stage(name,tick):
        manifest['completedStages'].append(name);manifest['seconds'][name]=time.perf_counter()-tick;(root/'run.json').write_text(json.dumps(manifest,indent=2)+'\n');print(name,round(manifest['seconds'][name],2),flush=True)
    current='analysis';guard=stages.safe_correction
    try:
        prepared=root/'prepared';prepared.mkdir()
        for name in ['source-reference.npz','control.npz']:shutil.copy2(base/'prepared'/name,prepared/name)
        source=prepared/'source-reference.npz';control=prepared/'control.npz';analysis=root/'analysis.json';tick=time.perf_counter();extra=[];native=list(c.get('nativeAttachmentVertices',()));support=None
        if case.get('analysisSource'):
            shutil.copy2(case['analysisSource'],analysis);a=stages.read_analysis(analysis);stage('saved-analysis-and-constraints',tick)
        elif c.get('constructionSource'):
            policy,automatic=build_policy(source,control,c['constructionSource'],root/'automatic-construction');c['constructionAnalysis']=str(policy);Path(case['config']).write_text(json.dumps(c,indent=2)+'\n');stage('automatic-construction-analysis',tick);tick=time.perf_counter()
        if not case.get('analysisSource'):
            if c.get('constructionAnalysis'):
                extra,more,support=construction_controls(source,control,c['constructionAnalysis'],root/'construction-analysis');native+=list(more)
            rigid_faces=json.loads(Path(c['constructionAnalysis']).read_text()).get('rigidNativeFaces',[]) if c.get('constructionAnalysis') else []
            a=analyze(np.load(source),np.load(control),json.loads((Path(c['assets'])/'materials.json').read_text()),c.get('materialRoles'),c.get('profileRadiusMm'),c.get('sharpAngleDegrees',40.),extra_protected_vertices=extra,native_attachment_vertices=native,native_rigid_faces=rigid_faces)
            if support:a['constructionControls']=support
            if 'reconstructionBoundaryCurves' in c:a['reconstructionBoundaryCurves']=c['reconstructionBoundaryCurves'];a.pop('freeRimAnalysis',None)
            save_analysis(analysis,a,source,control);stage('fresh-analysis',tick)
        current='reconstruction';tick=time.perf_counter();stages.reconstruct(source,control,analysis,c['snapshot'],c['assets'],root/'reconstruction',c.get('skinBendingWeightMm2',64.),c.get('layerSeparation'),c.get('reconstructionNormalInput','neutral'));stage('fresh-reconstruction',tick)
        ref=root/'reconstruction/normal-map-reference.npz';current='binding';tick=time.perf_counter();b,r=bind(np.load(ref),a,np.load(c['bodyAtlas']),c.get('skinUvConvention','identity'),c.get('bodyRegion'),c.get('bodyField'));bindings=root/'bindings';bindings.mkdir();np.savez_compressed(bindings/'bindings.npz',**b);(bindings/'report.json').write_text(json.dumps(r,indent=2)+'\n');del b;gc.collect();stage('fresh-bindings',tick)
        stages.safe_correction=proposed_correction
        current='refit';tick=time.perf_counter();stages.refit(ref,bindings/'bindings.npz',analysis,root/'refit',bindings/'bindings.npz');stage('fresh-refit',tick)
        current='postprocess';tick=time.perf_counter();stages.postprocess(root/'refit/mesh.npz',ref,root/'refit/attachments.npz',analysis,root/'postprocess',c.get('postprocessRadiusMm',12.),c.get('postprocessFidelityMm',5.),c.get('postprocessMaximumMovementMm',2.));stage('fresh-postprocess',tick);final=root/'postprocess/mesh.npz'
        if c.get('constructionAnalysis'):
            current='support-routing';tick=time.perf_counter();deform(ref,final,root/'refit/attachments.npz',analysis,c['constructionAnalysis'],root/'deformation');final=root/'deformation/mesh.npz';stage('current-support-routing',tick)
        current='audit';tick=time.perf_counter();result['geometryReview']=audit(case,final);stage('geometry-review',tick)
        s=np.load(ref);f=np.load(final);baseline=s['authoredCurveBaseline'];hard=np.asarray(a['reconstructionHardVertices'],int);uv=np.load(root/'refit/attachments.npz')['uvBackedVertex'];skin=np.zeros(len(s['triangles']),bool);skin[a['skinFace']]=True
        result['preservation']=dict(hardControlMaximumMovementMm=float(np.linalg.norm(s['position'][hard]-baseline[hard],axis=1).max()) if len(hard) else 0.,payloadUnchanged={k:np.array_equal(f[k],s[k]) for k in ['triangles','weights','boneNames','sourceFace','sourceBarycentric']},clothingUvUnchanged=bool(np.array_equal(f['uv'][~skin],s['uv'][~skin])),releasedNativeClothVertices=len(a['reconstructionReleasedNativeVertices']))
        current='render';tick=time.perf_counter();render_case(dict(case,finalMesh=str(final)));stage('fresh-render',tick)
        result.update(status='current-preview-complete',finalMesh=str(final),analysis=a['summary']);manifest.update(status='completed-shape-preview',finalMesh=str(final))
    except Exception as error:
        result.update(status='failed-current-stage',failedStage=current,error=str(error),traceback=traceback.format_exc());manifest.update(status='failed-current-stage',failedStage=current,error=str(error));print('FAILED',current,str(error),flush=True)
    finally:
        stages.safe_correction=guard;assert all(digest(p)==h for p,h in manifest['inputHashes'].items());result['seconds']=time.perf_counter()-tick0;(root/'run.json').write_text(json.dumps(manifest,indent=2)+'\n');(folder/'result.json').write_text(json.dumps(result,indent=2)+'\n');gc.collect()
    return result


def gallery(output):
    root=Path(output);cases=json.loads((root/'cases.json').read_text())['cases'];rows=[];cards=[]
    for case in cases:
        p=Path(case['folder'])/'result.json';r=json.loads(p.read_text()) if p.exists() else dict(case,status='pending');rows.append(r);rel=case['model'];picture=Path(case['folder'])/'shape-comparison.png'
        cards.append('<section><h2>'+html.escape(case['name'])+'</h2><p>'+html.escape(r['status'])+'</p>'+('<a href="'+rel+'/shape-comparison.png"><img src="'+rel+'/shape-comparison.png"></a>' if picture.exists() else '<pre>'+html.escape(r.get('error','Pending'))+'</pre>')+'<a href="'+rel+'/result.json">Run report</a></section>')
    (root/'batch-report.json').write_text(json.dumps(rows,indent=2)+'\n');(root/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Neutral ten-outfit review</title><style>body{background:#18202a;color:#edf2f7;font:16px system-ui;max-width:1550px;margin:auto;padding:20px}a{color:#8edcfa}img{width:100%}section{border-top:1px solid #586373;margin:30px 0}pre{white-space:pre-wrap}</style><h1>Neutral ten-outfit review</h1><p>Original, neutral reconstruction, AF refit: original normal textures and strengths in every column. All ten attempted with frozen code and fresh geometry and renders. Saved analysis and constraints are reused when recorded in the manifest. Shape previews; remaining constraints not certified.</p>'+''.join(cards),encoding='utf-8');return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--initialize',action='store_true');p.add_argument('--gallery',action='store_true');p.add_argument('--only',nargs='*');p.add_argument('--analysis-batch');args=p.parse_args()
    if args.initialize:initialize(args.output,args.analysis_batch)
    elif args.gallery:gallery(args.output)
    else:
        m=json.loads((Path(args.output)/'cases.json').read_text())
        for case in m['cases']:
            if args.only and case['model'] not in args.only:continue
            with (Path(case['folder'])/'pipeline.log').open('w',encoding='utf-8') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):r=run_case(case,m['codeHashes'])
            print(case['name'],r['status'],round(r['seconds'],1),r.get('error',''),flush=True)
