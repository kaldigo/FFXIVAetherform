"""Capture and probe failed operations on copies without changing solver policy."""
import argparse,inspect,json,linecache,sys
from pathlib import Path
import numpy as np


class Captured(RuntimeError):pass


def vector_state(folder,fn,args,kwargs):
    bound=inspect.signature(fn).bind(*args,**kwargs);bound.apply_defaults();values={};settings={}
    for k,v in bound.arguments.items():
        if k=='w':values.update({'w_'+name:value for name,value in v.items()})
        elif isinstance(v,np.ndarray):values[k]=v
        elif k!='unused' and v is not None:settings[k]=v
    np.savez_compressed(folder/'vector-input.npz',**values)
    (folder/'vector-settings.json').write_text(json.dumps(settings,indent=2))


def clearance_report(args,kwargs,source,enforce,original_fixed=None,before_contour=None):
    from reconstruction_layers import gaps
    from scipy.sparse import coo_matrix
    b=inspect.signature(enforce).bind(*args,**kwargs);b.apply_defaults();s=b.arguments
    t=s['triangles'];w=s['w'];p=s['candidate'];fixed=s['fixed'];direction=s['direction'];tol=s['tolerance']
    vertex=np.c_[t[w['clothFace']],t[w['skinFace']]];bary=np.c_[w['clothBary'],-w['skinBary']]
    values=bary*np.einsum('nkj,nj->nk',direction[vertex],w['normal'])
    C=coo_matrix((values.ravel(),(np.repeat(np.arange(len(vertex)),6),vertex.ravel())),shape=(len(vertex),len(p))).tocsr()[:,~fixed]
    authority=np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel());actual=gaps(p,t,w);deficit=w['sourceGapMm']-actual
    blocked=np.flatnonzero((authority<=1e-10)&(deficit>tol));details=[]
    prior=gaps(before_contour,t,w) if before_contour is not None else None
    for i in blocked:
        support=vertex[i][abs(bary[i])>1e-12]
        details.append(dict(witness=int(i),requiredGapMm=float(w['sourceGapMm'][i]),actualGapMm=float(actual[i]),
            deficitMm=float(deficit[i]),gapBeforeContourMm=float(prior[i]) if prior is not None else None,
            authority=float(authority[i]),allSupportVerticesFixed=bool(fixed[support].all()),
            support=support.tolist(),newlyFixedByContour=support[fixed[support]&~original_fixed[support]].tolist() if original_fixed is not None else [],
            clothFace=int(w['clothFace'][i]),skinFace=int(w['skinFace'][i]),
            clothNativeFace=int(source['sourceFace'][w['clothFace'][i]]),skinNativeFace=int(source['sourceFace'][w['skinFace'][i]])))
    return dict(constraints=len(vertex),violating=int((deficit>tol).sum()),blocked=len(blocked),details=details),s


def contour_trace(source,events,output=None):
    def tracer(frame,event,arg):
        if frame.f_code.co_name!='conform' or not frame.f_code.co_filename.endswith('garment_contact_contours.py'):return None
        if event=='line' and linecache.getline(frame.f_code.co_filename,frame.f_lineno).strip().startswith('if not bad.any():'):
            v=frame.f_locals
            if not all(k in v for k in ['attempts','bad','result','boundary','initial_cross']):return tracer
            # This line may be visited once per width. Save each completed trial.
            if len(events)>=len(v['attempts']):return tracer
            ids=np.flatnonzero(v['bad']);t=v['t'];q=v['q'];result=v['result'];cross=v['cross'];old=v['initial_cross'];boundary=v['boundary']
            faces=[]
            for f in ids:
                tv=t[f];ratio=float(cross[f]@old[f]/max(old[f]@old[f],1e-300))
                faces.append(dict(face=int(f),nativeFace=int(source['sourceFace'][f]),vertices=tv.tolist(),
                    allVerticesOnPinnedContour=bool(np.isin(tv,boundary).all()),boundaryVertexMask=np.isin(tv,boundary).tolist(),
                    doubleAreaBeforeMm2=float(np.linalg.norm(old[f])),doubleAreaAfterMm2=float(np.linalg.norm(cross[f])),projectedAreaRatio=ratio,
                    vertexMovementMm=np.linalg.norm(result[tv]-q[tv],axis=1).tolist(),centroidBeforeMm=q[tv].mean(0).tolist()))
            events.append(dict(widthMm=v['width'],badFaces=faces))
            if output is not None:np.savez_compressed(Path(output)/('width-'+str(v['width'])+'.npz'),position=result,triangles=t,badFaces=ids,boundary=boundary)
        return tracer
    return tracer


def capture(case,output):
    import garment_pipeline as stages
    import garment_transfer_clearance as clearance
    import garment_contact_contours as contours
    import reconstruction_layer_vector as vector
    from review_garment_batch import proposed_correction
    case=Path(case);out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((case/'config.json').read_text());r=json.loads((case/'result.json').read_text());g=case/'geometry'
    source=dict(np.load(g/'reconstruction/normal-map-reference.npz'));events=[];checks=[];context={}
    original_vector=vector.constrain;original_enforce=clearance.enforce;original_conform=contours.conform
    def vector_capture(*args,**kwargs):
        vector_state(out,original_vector,args,kwargs)
        raise Captured('Saved exact vector-solver input before expensive retry loop')
    vector.constrain=vector_capture
    if 'bind' not in r['timings']:
        from reconstruction_layers import reconstruct_layers
        from garment_topology import weld_garment,native_vertex_ids
        native=np.load(g/'prepared/source-reference.npz');control=np.load(g/'prepared/control.npz');v,t=weld_garment(native)
        ids=native_vertex_ids(t,control,len(v));analysis=stages.read_analysis(g/'analysis.json')
        source.update(authoredCurveBaseline=np.load(g/'reconstruction/control.npz')['position'],sourceNativeVertex=ids,
            fixedNativeVertex=np.asarray(analysis.get('reconstructionFixedNativeVertices',ids),int),
            fixedProfileVertex=np.asarray(analysis['reconstructionProtectedVertices'],int))
        analysis=dict(analysis,contactContours=contours.policy_for(native,control,analysis))
        field=stages.reconstruction_field(source,cfg['snapshot'],cfg['assets'],cfg.get('reconstructionNormalInput','neutral'))
        (out/'source-replay').mkdir()
        try:reconstruct_layers(source,control['position'],analysis,field,out/'source-replay',cfg.get('layerSeparation'))
        except Captured as e:context['stop']=str(e)
    else:
        def enforce_capture(*args,**kwargs):
            report,state=clearance_report(args,kwargs,source,original_enforce,context.get('originalFixed'),context.get('beforeContour'))
            checks.append(report)
            if 'originalFixed' not in context:context['originalFixed']=state['fixed'].copy()
            if report['blocked']:
                np.savez_compressed(out/'blocked-clearance.npz',source=state['source'],triangles=state['triangles'],candidate=state['candidate'],fixed=state['fixed'],direction=state['direction'],**{'w_'+k:v for k,v in state['w'].items()})
                raise Captured('Captured constraints blocked by fixed/directional controls')
            return original_enforce(*args,**kwargs)
        def conform_capture(*args,**kwargs):
            context['beforeContour']=args[1].copy()
            np.savez_compressed(out/'contour-input.npz',position=args[1],rotation=args[2])
            (out/'contour-policy.json').write_text(json.dumps(args[3],indent=2))
            old_trace=sys.gettrace();sys.settrace(contour_trace(source,events))
            try:return original_conform(*args,**kwargs)
            finally:sys.settrace(old_trace)
        clearance.enforce=enforce_capture;contours.conform=conform_capture;stages.safe_correction=proposed_correction
        try:stages.refit(g/'reconstruction/normal-map-reference.npz',g/'bindings/bindings.npz',g/'analysis.json',out/'refit-replay',g/'bindings/bindings.npz')
        except (Captured,ValueError) as e:context['stop']=str(e)
    record=dict(case=str(case.resolve()),originalFailure=r.get('error'),stop=context.get('stop'),clearanceChecks=checks,contourAttempts=events)
    (out/'capture-report.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2),flush=True)


def probe(folder,maximum_passes):
    import reconstruction_layer_vector as vector
    from reconstruction_layers import gaps
    folder=Path(folder);data=dict(np.load(folder/'vector-input.npz'));settings=json.loads((folder/'vector-settings.json').read_text())
    settings.update({k:v for k,v in data.items() if not k.startswith('w_')});settings['w']={k[2:]:v for k,v in data.items() if k.startswith('w_')}
    events=[]
    def tracer(frame,event,arg):
        if frame.f_code is not vector.constrain.__code__:return None
        if event=='line' and linecache.getline(frame.f_code.co_filename,frame.f_lineno).strip().startswith('if not bad.any():'):
            v=frame.f_locals
            if 'ratio' not in v or len(events)>v['step']:return tracer
            bad=np.flatnonzero(v['bad']);q=v['candidate'][v['t'][bad]];length=np.linalg.norm(q[:,[1,2,0]]-q[:,[0,1,2]],axis=2).max(1)
            entry=dict(passNumber=v['step']+1,iterations=v['it'],primal=v['primal'],dual=v['dual'],badFaces=bad.tolist(),
                badAreaRatio=v['ratio'][bad].tolist(),badDoubleAreaMm2=v['area'][bad].tolist(),minimumAltitudeMm=(v['area'][bad]/np.maximum(length,1e-300)).tolist(),
                trueClearanceDeficitMm=float((v['w']['sourceGapMm']-gaps(v['result'],v['t'],v['w'])).max()))
            if v['step']>0:
                ids=v['ids'][v['valid']];slack=np.asarray(v['cs']@v['x']-v['bounds'])[-len(ids):];scale=v['scale'][v['valid']]
                match=np.isin(ids,bad)
                entry['activeBadFaceLinearized']=[dict(face=int(f),constraintSlackMm=float(s),
                    predictedRatio=float(.1+s*k/a),areaMarginAsDisplacementMm=float(.05*a/k),actualRatio=float(v['ratio'][f]))
                    for f,s,k,a in zip(ids[match],slack[match],scale[match],v['area'][ids[match]])]
            events.append(entry);(folder/'vector-probe.json').write_text(json.dumps(events,indent=2));print(json.dumps(entry),flush=True)
            if len(events)>=maximum_passes:raise Captured('Stopped diagnostic probe after requested passes')
        return tracer
    old=sys.gettrace();sys.settrace(tracer)
    try:vector.constrain(**settings)
    except (Captured,ValueError) as e:print(str(e),flush=True)
    finally:sys.settrace(old)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['capture','probe']);p.add_argument('--case');p.add_argument('--output',required=True);p.add_argument('--passes',type=int,default=2);a=p.parse_args()
    if a.mode=='capture':capture(a.case,a.output)
    else:probe(a.output,a.passes)
