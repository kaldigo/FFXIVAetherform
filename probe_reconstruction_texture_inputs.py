"""Separate texture-normal input from final shading without changing working meshes."""
import argparse,contextlib,json,time,traceback
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image,ImageDraw,ImageFont
import garment_pipeline as stages
from garment_analysis import digest
from garment_binding import bind
from garment_deformation import run as deform
from reconstruct_gear_normals import GearNormalField
from normal_field import tangent_normal
from reference_surface import unit
from clean_reference import normals
from compare_rebuilt_material_normals import rebuilt_frames,MaterialSampler,uv_derivatives
from review_garment_batch import proposed_correction,bounds_for
from surface_diagnostics import raster

BASE=Path('outputs/ten-current-general-analysis-v4')
OUT=Path('outputs/reconstruction-texture-input-trial-v1')
MODELS=['c0201e6063_top','c0201e0649_dwn']


def filtered_maps(field,sigma_uv=1/256):
    """Low-pass tangent normal directions, then normalize; never smooth vertices."""
    for i,rg in enumerate(field.maps):
        n=tangent_normal(rg);h,w=rg.shape[:2]
        n=unit(gaussian_filter(n,sigma=(h*sigma_uv,w*sigma_uv,0),mode='wrap'))
        field.maps[i]=.5+.5*n[...,:2]
    return field


def run(model,mode):
    folder=OUT/model/mode
    if folder.exists():raise ValueError('Trial exists; preserve it and choose a new version')
    folder.mkdir(parents=True);base=BASE/model;cfg=json.loads((base/'config.json').read_text());source=base/'run/prepared/source-reference.npz';control=base/'run/prepared/control.npz';analysis=base/'run/analysis.json';a=stages.read_analysis(analysis)
    files=[source,control,analysis,base/'run/reconstruction/normal-map-reference.npz',Path(cfg['bodyAtlas'])]
    hashes={str(p):digest(p) for p in files};result=dict(model=model,mode=mode,status='running',inputHashes=hashes,stageSeconds={},scope='Only reconstruction texture-normal input changes. Current density, analysis, hard controls, free-rim policy, source-layer constraints and refit/cleanup/support algorithms are retained. Full original maps are used for all final shading. Shape preview, not production geometry acceptance.')
    original_field=stages.GearNormalField;original_guard=stages.safe_correction;start=time.perf_counter();current='reconstruction'
    class TrialField(GearNormalField):
        def __init__(self,*args):
            super().__init__(*args)
            if mode=='neutral':self.strength=[0. for _ in self.strength]
            elif mode=='filtered':filtered_maps(self)
            else:raise ValueError(mode)
            self.settings=dict(textureInputMode=mode,gaussianSigmaUv=1/256 if mode=='filtered' else 0.,filter='Normalized tangent-normal vector Gaussian in texture space; wrap boundary; no semantic or UV-island classifier.')
    try:
        with (folder/'pipeline.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            tick=time.perf_counter();stages.GearNormalField=TrialField
            stages.reconstruct(source,control,analysis,cfg['snapshot'],cfg['assets'],folder/'reconstruction',cfg.get('skinBendingWeightMm2',64.),cfg.get('layerSeparation'),normal_input='full');stages.GearNormalField=original_field;result['stageSeconds']['reconstruction']=time.perf_counter()-tick
            ref=folder/'reconstruction/normal-map-reference.npz';current='binding';tick=time.perf_counter();b,report=bind(np.load(ref),a,np.load(cfg['bodyAtlas']),cfg.get('skinUvConvention','identity'),cfg.get('bodyRegion'));bindings=folder/'bindings';bindings.mkdir();np.savez_compressed(bindings/'bindings.npz',**b);(bindings/'report.json').write_text(json.dumps(report,indent=2)+'\n');del b;result['stageSeconds']['binding']=time.perf_counter()-tick
            stages.safe_correction=proposed_correction;current='refit';tick=time.perf_counter();stages.refit(ref,bindings/'bindings.npz',analysis,folder/'refit',bindings/'bindings.npz');result['stageSeconds']['refit']=time.perf_counter()-tick
            current='postprocess';tick=time.perf_counter();stages.postprocess(folder/'refit/mesh.npz',ref,folder/'refit/attachments.npz',analysis,folder/'postprocess',cfg.get('postprocessRadiusMm',12.),cfg.get('postprocessFidelityMm',5.),cfg.get('postprocessMaximumMovementMm',2.));result['stageSeconds']['postprocess']=time.perf_counter()-tick
            current='support';tick=time.perf_counter();deform(ref,folder/'postprocess/mesh.npz',folder/'refit/attachments.npz',analysis,cfg['constructionAnalysis'],folder/'deformation');result['stageSeconds']['support']=time.perf_counter()-tick
            s=np.load(ref);raw=np.load(base/'run/reconstruction/normal-map-reference.npz');q=np.load(folder/'deformation/mesh.npz');hard=np.array(a['reconstructionHardVertices'],int);uv=np.load(folder/'refit/attachments.npz')['uvBackedVertex'];initial=np.load(folder/'refit/mesh.npz')['position']
            result['preservation']=dict(hardMovementMm=float(np.linalg.norm(s['position'][hard]-s['authoredCurveBaseline'][hard],axis=1).max()),uvAttachmentDriftMm=float(np.linalg.norm(q['position'][uv]-initial[uv],axis=1).max()) if uv.any() else 0.,sourceUvUnchanged=bool(np.array_equal(s['uv'],raw['uv'])),payloadUnchanged={k:bool(np.array_equal(q[k],raw[k])) for k in ['triangles','weights','boneNames','sourceFace','sourceBarycentric']})
            assert result['preservation']['hardMovementMm']==0 and result['preservation']['uvAttachmentDriftMm']==0 and result['preservation']['sourceUvUnchanged'] and all(result['preservation']['payloadUnchanged'].values())
            result.update(status='complete-shape-preview',reference=str(ref),finalMesh=str(folder/'deformation/mesh.npz'))
    except Exception as error:result.update(status='failed',failedStage=current,error=str(error),traceback=traceback.format_exc())
    finally:
        stages.GearNormalField=original_field;stages.safe_correction=original_guard
        assert all(digest(p)==sha for p,sha in hashes.items())
        result['seconds']=time.perf_counter()-start;(folder/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(model,mode,result['status'],round(result['seconds'],1),result.get('error',''),flush=True)


def calibration(s,field):
    du,dv,_,valid=uv_derivatives(s['sourcePosition'],s['sourceUv']);signs={}
    for mid in np.unique(field.material):
        select=valid&(field.material==mid);u=np.sum(unit(du)*unit(field.t.mean(1)),axis=1)[select];v=np.sum(unit(dv)*unit(field.b.mean(1)),axis=1)[select];signs[int(mid)]=[float(np.sign(np.median(u))),float(np.sign(np.median(v)))]
    return signs


def render(model):
    base=BASE/model;folder=OUT/model;cfg=json.loads((base/'config.json').read_text());s=dict(np.load(base/'run/reconstruction/normal-map-reference.npz'));t=s['triangles'];flat=np.load(base/'run/prepared/control.npz')['position'];field=GearNormalField(s,cfg['snapshot'],cfg['assets']);signs=calibration(s,field);mat=s['sourceMaterial'][s['sourceFace']];a=json.loads((base/'run/analysis.json').read_text());palette={m:([111,173,195] if role['role']=='skin' else [220,180,115]) for m,role in a['materialRoles'].items()}
    if model=='c0201e0649_dwn':palette['2']=[105,128,177]
    colors=np.array([palette[str(int(m))] for m in mat]);center=flat[t].mean(1)
    low,high,views=(np.array([-125,980,-110]),np.array([125,1185,125]),['front','side']) if model==MODELS[0] else (np.array([-185,755,-130]),np.array([185,910,130]),['front','back','side'])
    roi=np.all(center>=low,axis=1)&np.all(center<=high,axis=1);ids=np.flatnonzero(roi);vertex=np.unique(t[roi]);parent=s['sourceFace'];bc=s['sourceBarycentric'].mean(1);target=field.sample(parent[ids],bc[ids]);report=dict(model=model,roiNativeSourceBoundsMm=[low.tolist(),high.tolist()],renderNormalMaps='Full original textures and unchanged strengths in every mapped column, including skin via retained source UVs.',appearance={})
    for phase in ['reconstruction','refit']:
        rawpath=base/('run/reconstruction/normal-map-reference.npz' if phase=='reconstruction' else 'run/deformation/mesh.npz');columns=[('Original + map',flat,None),('Current / full-map input',np.load(rawpath)['position'],s)]
        for mode in ['neutral','filtered']:
            r=json.loads((folder/mode/'result.json').read_text())
            if r['status']!='complete-shape-preview':raise ValueError('Cannot substitute a failed '+mode+' trial')
            columns.append(('Neutral input' if mode=='neutral' else 'Filtered input',np.load(r['reference'] if phase=='reconstruction' else r['finalMesh'])['position'],s))
        points=np.concatenate([q[vertex] for _,q,_ in columns]);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20)
        samplers=[None]+[MaterialSampler(s,field,rebuilt_frames(q,t,s['uv'],mat,signs)) for _,q,_ in columns[1:]];geon=[normals(q,t)[t] for _,q,_ in columns]
        if phase=='reconstruction':
            for col,(title,q,_) in enumerate(columns[1:],1):
                mapped=samplers[col].sample(ids,np.full((len(ids),3),1/3));angle=np.degrees(np.arccos(np.clip(np.sum(mapped*target,axis=1),-1,1)));plain=unit(np.mean(geon[col][ids],axis=1));ga=np.degrees(np.arccos(np.clip(np.sum(plain*target,axis=1),-1,1)));movement=np.linalg.norm(q[vertex]-columns[1][1][vertex],axis=1)
                report['appearance'][title]=dict(mappedNormalRmsDegrees=float(np.sqrt(np.mean(angle**2))),mappedNormalP95Degrees=float(np.percentile(angle,95)),geometryNormalRmsDegrees=float(np.sqrt(np.mean(ga**2))),movementFromCurrentRoiMm=dict(maximum=float(movement.max()),p95=float(np.percentile(movement,95))))
        for mapped in [True,False]:
            image=Image.new('RGB',(2000,len(views)*440+105),'#18202a');draw=ImageDraw.Draw(image)
            for row,view in enumerate(views):
                bounds=bounds_for(points,view)
                if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
                for col,(title,q,_) in enumerate(columns):
                    def sample(fi,bary):
                        f=ids[fi]
                        if col:return samplers[col].sample(f,bary)
                        return field.sample(parent[f],np.einsum('ni,nij->nj',bary,s['sourceBarycentric'][f]))
                    layer,_,_=raster(q[t[roi]],view,bounds,(500,390),vertex_normals=geon[col][roi],normal_sampler=sample if mapped or col==0 else None,face_colors=colors[roi],tight_bounds=True);image.paste(layer,(col*500,row*440+38));draw.text((col*500+8,row*440+8),view.title()+' / '+title,font=font,fill='white')
            draw.text((12,len(views)*440+8),phase.title()+' / '+('Full original normal maps applied in all columns.' if mapped else 'Geometry-only variants; original reference retains its normal map.'),font=font,fill='white');draw.text((12,len(views)*440+40),'Neutral/filtered changes the solve input only. Filter sigma: 8 texels at 2048 resolution. Matched diagnostic lighting.',font=font,fill='white');image.save(folder/(phase+('-with-maps.png' if mapped else '-geometry.png')))
    (folder/'comparison-report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',choices=MODELS,required=True);p.add_argument('--mode',choices=['neutral','filtered']);p.add_argument('--render',action='store_true');args=p.parse_args()
    if args.render:render(args.model)
    else:run(args.model,args.mode)
