"""Fresh Ao Dai reconstruction/refit with analyzed cloth-interior controls."""
import json,time,shutil,contextlib,traceback,argparse
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import garment_pipeline as stages
from garment_analysis import analyze,save_analysis,digest
from garment_construction_controls import construction_controls
from garment_binding import bind
from garment_deformation import run as deform
from review_garment_batch import proposed_correction,bounds_for
from reconstruct_gear_normals import GearNormalField
from clean_reference import normals
from surface_diagnostics import raster

BASE=Path('outputs/nine-outfit-current-v1/c0201e6043_top/run')
OUT=Path('outputs/ao-dai-cloth-interiors-v1')
PREVIOUS=Path('outputs/all-analyzed-drapes-v1/ao-dai/mesh.npz')


def render():
    root=OUT/'run';s=np.load(root/'reconstruction/normal-map-reference.npz');t=s['triangles'];old=np.load(PREVIOUS)['position'];new=np.load(root/'deformation/mesh.npz')['position'];cfg=json.loads((OUT/'config.json').read_text());field=GearNormalField(s,cfg['snapshot'],cfg['assets']);a=json.loads((root/'analysis.json').read_text());skin=np.zeros(len(t),bool);skin[np.asarray(a['skinFace'],int)]=True;colors=np.where(skin[:,None],[111,173,195],[220,180,115]);points=np.r_[s['sourcePosition'].reshape(-1,3),old,new];font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20);image=Image.new('RGB',(1560,2220),'#18202a');draw=ImageDraw.Draw(image)
    for row,view in enumerate(['front','back','side']):
        bounds=bounds_for(points,view)
        if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
        for col,(title,q) in enumerate([('Original vanilla + normals',None),('Previous AF / fixed interior',old),('New AF / free cloth interior',new)]):
            if q is None:
                tri=s['sourcePosition'];sample=field.sample;ns=None;cs=np.array([[111,173,195] if a['materialRoles'][str(int(m))]['role']=='skin' else [220,180,115] for m in s['sourceMaterial']])
            else:tri=q[t];sample=None;ns=normals(q,t)[t];cs=colors
            layer,_,_=raster(tri,view,bounds,(520,680),vertex_normals=ns,normal_sampler=sample,face_colors=cs,tight_bounds=True);image.paste(layer,(col*520,row*710+35));draw.text((col*520+8,row*710+5),view.title()+' / '+title,font=font,fill='white')
    draw.text((12,2145),'Full garment. Previous and new AF results both use support routing for identified front and rear drapes.',font=font,fill='white');draw.text((12,2176),'New analysis preserves seam/support controls; actual normal map integrated into geometry. Fresh geometry normals on AF.',font=font,fill='white');image.save(OUT/'full-refit-comparison.png')


def run():
    if OUT.exists():raise ValueError('Use a new output directory')
    OUT.mkdir(parents=True);root=OUT/'run';root.mkdir();config=json.loads((BASE.parent/'config.json').read_text());config.update(output=str(root),constructionAnalysis='construction-ao-dai-all-drapes.json');(OUT/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    inputs=[BASE/'prepared/source-reference.npz',BASE/'prepared/control.npz',BASE/'reconstruction/normal-map-reference.npz',PREVIOUS];manifest=dict(status='running',inputHashes={str(p):digest(p) for p in inputs},completedStages=[],seconds={},codeHashes={p:digest(p) for p in ['garment_analysis.py','garment_construction_controls.py','garment_pipeline.py','reconstruction_layers.py','rerun_ao_dai_cloth_interiors.py']},shapePreview=True)
    def stage(name,started):
        manifest['completedStages'].append(name);manifest['seconds'][name]=time.perf_counter()-started;(root/'run.json').write_text(json.dumps(manifest,indent=2)+'\n');print(name,round(manifest['seconds'][name],2),flush=True)
    prepared=root/'prepared';prepared.mkdir()
    for name in ['source-reference.npz','control.npz']:shutil.copy2(BASE/'prepared'/name,prepared/name)
    source=prepared/'source-reference.npz';control=prepared/'control.npz';analysis=root/'analysis.json';tick=time.perf_counter();extra,native,support=construction_controls(source,control,config['constructionAnalysis'],root/'construction-analysis')
    a=analyze(np.load(source),np.load(control),json.loads((Path(config['assets'])/'materials.json').read_text()),config.get('materialRoles'),extra_protected_vertices=extra,native_attachment_vertices=native);a['constructionControls']=support;save_analysis(analysis,a,source,control);stage('fresh-analysis',tick);print(a['summary'],support['supportInterfaceVertices'],flush=True)
    original_guard=stages.safe_correction
    try:
        tick=time.perf_counter();stages.reconstruct(source,control,analysis,config['snapshot'],config['assets'],root/'reconstruction');stage('fresh-reconstruction',tick)
        ref=root/'reconstruction/normal-map-reference.npz';tick=time.perf_counter();b,report=bind(np.load(ref),a,np.load(config['bodyAtlas']),config.get('skinUvConvention','identity'),config.get('bodyRegion'));folder=root/'bindings';folder.mkdir();np.savez_compressed(folder/'bindings.npz',**b);(folder/'report.json').write_text(json.dumps(report,indent=2)+'\n');stage('fresh-bindings',tick)
        # Same explicit shape-preview correction policy as the preceding full
        # outfit comparison. Production guards are restored after the preview.
        stages.safe_correction=proposed_correction
        tick=time.perf_counter();stages.refit(ref,folder/'bindings.npz',analysis,root/'refit',folder/'bindings.npz');stage('fresh-refit',tick)
        tick=time.perf_counter();stages.postprocess(root/'refit/mesh.npz',ref,root/'refit/attachments.npz',analysis,root/'postprocess');stage('fresh-postprocess',tick)
        tick=time.perf_counter();deform(ref,root/'postprocess/mesh.npz',root/'refit/attachments.npz',analysis,config['constructionAnalysis'],root/'deformation');stage('all-drape-support-routing',tick)
        tick=time.perf_counter();render();stage('full-garment-comparison',tick)
        assert all(digest(p)==h for p,h in manifest['inputHashes'].items());manifest.update(status='completed-shape-preview',finalMesh=str(root/'deformation/mesh.npz'))
    except Exception as error:
        manifest.update(status='failed',error=str(error),traceback=traceback.format_exc());raise
    finally:
        stages.safe_correction=original_guard;(root/'run.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output');args=parser.parse_args()
    if args.output:OUT=Path(args.output)
    with contextlib.redirect_stderr(__import__('sys').stdout):run()
