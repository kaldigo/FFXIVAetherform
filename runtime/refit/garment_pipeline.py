"""Garment-independent stages driven by saved analysis and explicit inputs.

Input mesh lineage is triangle/corner barycentric lineage from the native mesh.
Binding files hold source/effective target anchors, body rotations and UV masks;
they are outfit data, never hidden constants in the geometry algorithms.
"""
import argparse,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from garment_analysis import analyze,save_analysis,digest
from garment_geometry import operator,curve_fit,safe_correction,curvature_system
from reference_surface import patches,evaluate,write_obj,areas
from clean_reference import normals
from reconstruct_gear_normals import GearNormalField
from reconstruct_normal_map import run as integrate
from garment_topology import weld_garment,native_vertex_ids


def stats(values):
    values=np.asarray(values)
    return dict(count=len(values),median=float(np.median(values)) if len(values) else 0.,p95=float(np.percentile(values,95)) if len(values) else 0.,maximum=float(values.max()) if len(values) else 0.)


def read_analysis(path):
    analysis=json.loads(Path(path).read_text())
    for file,sha in analysis.get('inputHashes',{}).items():
        if digest(file)!=sha:raise ValueError('Analysis input changed: '+file)
    return analysis


def validate_topology(mesh,source):
    if not np.array_equal(mesh['triangles'],source['triangles']):raise ValueError('Reference and refit topology differ')
    if mesh['position'].shape!=source['position'].shape:raise ValueError('Reference vertex count differs')


def validate_analysis_mesh(mesh,analysis):
    """Feature vertex IDs are meaningful only for their analyzed lineage."""
    for path in analysis.get('inputHashes',{}):
        if Path(path).suffix!='.npz':continue
        with np.load(path) as control:
            keys=['triangles','sourceFace','sourceBarycentric']
            if not all(k in control for k in keys):continue
            if not all(k in mesh and np.array_equal(mesh[k],control[k]) for k in keys):raise ValueError('Mesh lineage differs from garment analysis')
            return
    raise ValueError('Analysis has no hashed control mesh lineage')


def export(folder,mesh,name='garment.obj'):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);np.savez(folder/'mesh.npz',**mesh)
    t=mesh['triangles'];write_obj(folder/name,mesh['position'],t,normals(mesh['position'],t)[t],mesh['uv'],mesh['group'])


def reconstruction_field(source,snapshot,assets,mode='neutral'):
    """Keep authored curvature; texture normals belong to final shading by default."""
    if mode not in ('neutral','full'):raise ValueError('Unknown reconstruction normal input: '+str(mode))
    field=GearNormalField(source,snapshot,assets,load_textures=mode!='neutral');strength=list(field.strength)
    if mode=='neutral':field.strength=[0. for _ in strength]
    field.settings=dict(getattr(field,'settings',{}),reconstructionNormalInput=mode,sourceMaterialNormalStrengths=strength,textureNormalInfluence=0. if mode=='neutral' else 1.,authoredGeometryNormalsRetained=True,textureAssetsRead=mode!='neutral')
    return field


def needs_panel_projection(spans, offsets, has_skin):
    """Do not pin a generated panel on the wrong side of its source contact."""
    # Skin clearance can absorb small changes in spacing. A reversal of
    # layer order must be corrected before the panel becomes a constraint.
    tolerance = .002
    budget = 1. if has_skin else tolerance
    error = np.linalg.norm(spans - offsets, axis=1)
    signed = np.einsum("ij,ij->i", spans, offsets)
    reversed_gap = signed < -tolerance * np.linalg.norm(offsets, axis=1)
    return bool((error > budget).any() or reversed_gap.any())


def reconstruct(source_path,control_path,analysis_path,snapshot,assets,output,skin_bending=None,layer_separation=None,normal_input='neutral', *, preserve_source_clearance=False, adjust_lining=None, panel=None, shared_layers=False):
    out=Path(output)
    if out.exists():raise ValueError('Use a new reconstruction output directory')
    from array_archive import cache_arrays
    out.mkdir(parents=True);source=dict(np.load(source_path));control=cache_arrays(np.load(control_path));analysis=read_analysis(analysis_path)
    validate_analysis_mesh(control,analysis)
    if digest(source_path) not in analysis['inputHashes'].values():raise ValueError('Source differs from garment analysis')
    from reconstruction_closures import detect as detect_closures,protect as protect_closures,lock_controls
    closure=detect_closures(source);analysis,closure_report=protect_closures(analysis,control,closure)
    v,t=weld_garment(source);pn,_=patches(source['sourcePosition'],source['sourceNormal'],t,flat_faces=closure)
    linear_closure={key:value.copy() for key,value in pn.items()} if closure.any() else None
    field=reconstruction_field(source,snapshot,assets,normal_input)
    if closure.any():field.valid=field.valid.copy();field.valid[closure]=False
    if analysis.get('reconstructionBoundaryCurves'):
        from reconstruction_boundary_curves import apply_boundary_curves,apply_detected_boundary_curves
        boundary_solver=apply_detected_boundary_curves if analysis.get('freeRimAnalysis') else apply_boundary_curves
        pn,boundary_report=boundary_solver(source,v,t,pn,field,analysis['reconstructionBoundaryCurves'])
        (out/'boundary-reconstruction-report.json').write_text(json.dumps(boundary_report,indent=2)+'\n')
    from garment_contact_contours import policy_for,reconstruct as contact_reconstruct
    contact=policy_for(source,control,analysis)
    pn,contact_report=contact_reconstruct(source,v,t,pn,field,contact)
    analysis=dict(analysis,contactContours=contact)
    (out/'contact-boundary-reconstruction-report.json').write_text(json.dumps(contact_report,indent=2)+'\n')
    if closure.any():pn=lock_controls(pn,source,t,closure,linear_closure)
    (out/'closure-reconstruction-report.json').write_text(json.dumps(closure_report,indent=2)+'\n')
    samples=evaluate(pn,np.repeat(control['sourceFace'],3),control['sourceBarycentric'].reshape(-1,3));_,first=np.unique(control['triangles'].ravel(),return_index=True);baseline=samples[first]
    native_ids=native_vertex_ids(t,control,len(v))
    if np.linalg.norm(control['position'][native_ids]-v,axis=1).max()>1e-3:raise ValueError('Control is missing native vertices')
    baseline[native_ids]=v;ct=control['triangles'];skin=np.asarray(analysis['skinFace'],int)
    from garment_boundary_spacing import detect as detect_spacing,project as project_spacing
    cloth=np.array([analysis['materialRoles'][str(int(m))]['role']=='cloth' for m in source['sourceMaterial'][control['sourceFace']]])
    sheets=np.asarray(analysis['sourceSheets'])[control['sourceFace']] if 'sourceSheets' in analysis else None
    spacing=detect_spacing(control['position'],ct,cloth,face_sheets=sheets)
    from garment_contact_contours import contact_spacing
    spacing,paired_spacing_report=contact_spacing(control['position'],contact,spacing)
    fixed=np.zeros(len(baseline),bool);fixed[native_ids]=True
    pins = analysis.get('waistPins', [])
    fixed[pins] = True
    baseline[pins] = control['position'][pins]
    shared = None
    if preserve_source_clearance and shared_layers:
        from shared_reconstruction import source_links
        shared = source_links(control['position'], ct, cloth, sheets,
                              control['sourceFace'], source['sourcePosition'])
    baseline,spacing_report=project_spacing(control['position'],ct,baseline,spacing,fixed,shared=shared)
    if panel is not None:
        proposed = panel.scaffold(baseline)
        # Generated panel curvature cannot overwrite measured sheet gaps
        # or the waist. Check it before the free panel is used as height pins.
        proposed[pins] = control['position'][pins]
        ids = spacing['vertices']
        spans = np.einsum('ni,nij->nj',spacing['weights'],proposed[ids])
        if needs_panel_projection(spans, spacing['offset'], len(skin) > 0):
            proposed[fixed] = baseline[fixed]
            proposed,spacing_report = project_spacing(control['position'],ct,proposed,spacing,fixed,shared=shared)
        baseline = proposed
        panel.base = baseline.copy()
        panel.free = np.setdiff1d(panel.ids, panel.sewn)
    spacing_report['physicalContactContours']=paired_spacing_report
    (out/'boundary-spacing-report.json').write_text(json.dumps(spacing_report,indent=2)+'\n')
    if skin_bending is None:skin_bending=0. if normal_input=='neutral' else 64.
    # Neutral authored normals are already smoothness evidence. Penalizing
    # height changes relative to the PN scaffold retains its sampling bumps.
    regularizer=None
    if skin_bending:
        L,mass=operator(baseline,ct[skin]);regularizer=skin_bending*(L.T@diags(1/mass)@L)
    baseline[pins] = control['position'][pins]
    # The integration pass consumes the same arrays and returns its mesh
    # directly. Only the completed reconstruction is a runtime artifact.
    arrays = source, dict(position=baseline,triangles=ct,sourceFace=control['sourceFace'],
                          sourceBarycentric=control['sourceBarycentric'])
    if not preserve_source_clearance:
        np.savez(out/'source-reference.npz',**source)
        np.savez(out/'control.npz',**arrays[1])
    args=SimpleNamespace(reference=out/'source-reference.npz',assets=assets,output=out,control=out/'control.npz',position_weight=.0001,fixed_vertices=np.asarray(analysis['reconstructionProtectedVertices'],int),height_regularizer=regularizer,spacing=spacing)
    if panel is not None:
        args.height_pins = np.union1d(args.fixed_vertices, panel.free)
    args.adjust_lining = adjust_lining
    args.shared = shared
    source_clearance = None
    if preserve_source_clearance and 0 < len(skin) < len(ct):
        from v4_source_clearance import SourceClearance
        source_clearance = SourceClearance(control["position"], skin, contact)
        args.clearance_rows = source_clearance.rows
    try:
        g=integrate(args,field,arrays=arrays)
    except ValueError as error:
        if source_clearance is None:
            raise
        (out/'solve-height.npy').unlink(missing_ok=True)
        (out/'source-clearance-retry.json').write_text(json.dumps({"reason": str(error)}, indent=2))
        args.clearance_rows = None
        g=integrate(args,field,arrays=arrays)
    (out/'input-manifest.json').write_text(json.dumps(dict(inputHashes={str(x):digest(x) for x in [source_path,control_path,analysis_path,snapshot,Path(assets)/'materials.json']},skinBendingWeightMm2=skin_bending),indent=2)+'\n')
    g['authoredCurveBaseline']=baseline;g['fixedNativeVertex']=np.asarray(analysis.get('reconstructionFixedNativeVertices',native_ids),int);g['sourceNativeVertex']=native_ids;g['fixedProfileVertex']=np.asarray(analysis['reconstructionProtectedVertices'],int)
    g['boundarySpacingVertex']=spacing['vertices'];g['boundarySpacingWeight']=spacing['weights'];g['boundarySpacingOffset']=spacing['offset']
    g['contactContourPolicy']=np.array(json.dumps(contact))
    separation={} if layer_separation is None else dict(layer_separation)
    if preserve_source_clearance and (panel is not None or not len(skin)):
        # A generated curvature guide can itself be folded. Resolve that
        # before treating its directions and hard contacts as measurements.
        def area_vectors(points):
            a,b,c=points[ct].transpose(1,0,2)
            return np.cross(b-a,c-a)
        native=area_vectors(control['position'])
        reversed_faces=np.einsum('ij,ij->i',native,area_vectors(g['position']))<=0
        if reversed_faces.any():
            from reconstruction_layers import retain_source_contacts
            g['position'],retained=retain_source_contacts(
                control['position'],ct,g['position'],spacing,None,1.e-4,panel)
            print('Restored source orientation before layer constraints',retained,flush=True)
    layer_report={}
    if separation.pop('enabled',True):
        from reconstruction_layers import reconstruct_layers
        raw_witnesses = source_clearance.witnesses if source_clearance is not None else None
        g,layer_report=reconstruct_layers(g,control['position'],analysis,field,out,separation,raw_witnesses,
                                          source_contacts=preserve_source_clearance,panel=panel)
        report=json.loads((out/'normal-map-report.json').read_text())
        report['uncoupledGeometryError']=report['reconstructedGeometryError']
        report['reconstructedGeometryError']=layer_report.get('normalErrorAfter',report['reconstructedGeometryError'])
        report['layerSeparation']=layer_report
        report['method']='Normal-field integration followed by coupled source-layer constraints'
        report['minimumTriangleAreaMm2']=float(areas(g['position'][ct]).min())
        report['areaRatioMin']=float((areas(g['position'][ct])/areas(baseline[ct])).min())
        report['areaRatioMax']=float((areas(g['position'][ct])/areas(baseline[ct])).max())
        displacement=np.linalg.norm(g['position']-baseline,axis=1)
        report['movementFromNativeFlatMm']=dict(max=float(displacement.max()),p95=float(np.percentile(displacement,95)))
        old_cross=np.cross(baseline[ct[:,1]]-baseline[ct[:,0]],baseline[ct[:,2]]-baseline[ct[:,0]])
        new_cross=np.cross(g['position'][ct[:,1]]-g['position'][ct[:,0]],g['position'][ct[:,2]]-g['position'][ct[:,0]])
        reversed_face=np.sum(old_cross*new_cross,axis=1)<=0
        report['reversedAgainstFlat']=int(reversed_face.sum())
        report['reversedMeasuredFaces']=int((reversed_face&g['normalMapTargetValid']).sum())
        (out/'normal-map-report.json').write_text(json.dumps(report,indent=2)+'\n')
        if not preserve_source_clearance:write_obj(out/'vanilla-normal-map.obj',g['position'],ct,g['normal'],g['uv'],g['group'])
    if preserve_source_clearance:
        from gap_trial import preserve
        from garment_topology import physical_corner_normals, physical_reverse_faces
        skin_mask=np.zeros(len(ct),bool)
        skin_mask[skin]=True
        gap_report={'sharedSamples': 0 if shared is None else shared.links.shape[0]}
        from reconstruction_layers import retain_source_contacts
        def matched(points):
            return tie_motion(points,control['position'],source.get('commonIds'),ct,spacing,
                              np.array(analysis['reconstructionProtectedVertices'],int),skin)
        g['position']=matched(g['position'])
        g['position']=preserve(g,control['position'],skin_mask,np.asarray(analysis['sourceSheets']),gap_report,
                               native_recovery=not shared_layers, draped=bool(analysis.get('sourceDrapePairs')))
        if len(spacing['vertices']):
            delta=np.einsum('ni,nij->nj',spacing['weights'],g['position'][spacing['vertices']])-spacing['offset']
            if np.max(np.linalg.norm(delta,axis=1))>.002:
                g['position'],gap_report['retainedVertices']=retain_source_contacts(
                    control['position'],ct,g['position'],spacing,raw_witnesses if layer_report else None,1.e-4,panel)
        if panel is None and gap_report['reason'] in ('stalled','iteration_limit') and len(skin):
            g['position']=follow_close_layers(g,control['position'],skin_mask,analysis['sourceSheets'],gap_report)
        (out/'source-gap.json').write_text(json.dumps(gap_report,indent=2))
        g['position']=matched(g['position'])
        reverse=physical_reverse_faces(g)
        g['normal']=physical_corner_normals(g['position'],ct,reverse)
    spacing_error=np.linalg.norm(np.einsum('ni,nij->nj',spacing['weights'],g['position'][spacing['vertices']])-spacing['offset'],axis=1)
    spacing_report['finalMaximumSpacingErrorMm']=float(spacing_error.max(initial=0))
    (out/'boundary-spacing-report.json').write_text(json.dumps(spacing_report,indent=2)+'\n')
    if spacing_error.max(initial=0)>.002:raise ValueError('Normal reconstruction changed source sheet contact spacing')
    np.savez(out/'normal-map-reference.npz',**g)
    return g


def refit(source_path,binding_path,analysis_path,output,uv_path=None,extension_radius=15.):
    out=Path(output)
    if out.exists():raise ValueError('Use a new refit output directory')
    out.mkdir(parents=True);g=dict(np.load(source_path));a=dict(np.load(binding_path));analysis=read_analysis(analysis_path)
    validate_analysis_mesh(g,analysis)
    p=g['position'];t=g['triangles'];R=a['bodyRotation'];fixed=a['uvBackedVertex'].astype(bool)
    from garment_contact_contours import policy_for,conform
    contact=policy_for(g,g,analysis);analysis=dict(analysis,contactContours=contact)
    if R.shape!=(len(p),3,3) or fixed.shape!=(len(p),):raise ValueError('Binding shape differs from mesh')
    if not np.allclose(R@R.transpose(0,2,1),np.eye(3),atol=1e-8) or not np.allclose(np.linalg.det(R),1.,atol=1e-8):raise ValueError('Binding rotations must be proper rotations')
    offset=p-a['sourceAnchor'];carried=np.einsum('nij,nj->ni',R,offset);initial=a['effectiveTargetAnchor']+carried
    from garment_transfer_clearance import prepare,enforce,pack
    clearance=prepare(p,t,analysis,a);clearance_report={};constrained_initial=initial
    if clearance is not None:
        w,direction,clearance_fixed=clearance
        constrained_initial,clearance_report['initial']=enforce(p,t,initial,w,direction,clearance_fixed)
    curves=[x for x in analysis['curves'] if x['shapeConstraint']]
    edge,target,reports=curve_fit(p,constrained_initial,R,curves,fixed)
    known=fixed.copy();known[edge]=True;free=np.flatnonzero(~known);pins=np.flatnonzero(known);L,mass=operator(p,t);Q=diags(mass)+extension_radius**2*L
    correction=np.zeros_like(p);correction[edge]=target[edge]-constrained_initial[edge];correction[fixed]=0
    if len(free):correction[free]=spsolve(Q[free][:,free].tocsc(),-Q[free][:,pins]@correction[pins])
    result,history=safe_correction(constrained_initial,t,correction,max_move=5.)
    contact_before=result.copy()
    result,contact_fixed,contact_changed,contact_report=conform(g,result,R,contact)
    if clearance is not None:
        from garment_transfer_clearance import enforce_contact
        contour_target=result.copy()
        result,clearance_report['afterCurves']=enforce_contact(p,t,result,w,direction,clearance_fixed|contact_fixed,
            contact_fixed,contact_report.get('skinTransitionVertices',[]),analysis['skinFace'])
        contour_adjustment=np.linalg.norm(result-contour_target,axis=1)
        contact_report['clearanceFeasibilityCorrectionMm']=stats(contour_adjustment[contact_fixed])
        contact_changed|=np.linalg.norm(result-contact_before,axis=1)>1e-8
    effective=a['effectiveTargetAnchor']+(result-initial);unadjusted=fixed&~contact_changed;effective[unadjusted]=a['effectiveTargetAnchor'][unadjusted]
    mesh={k:g[k] for k in ['triangles','uv','weights','boneNames','group','sourceFace','sourceBarycentric']};mesh['position']=result
    if uv_path is not None:
        uv=np.load(uv_path)['uv']
        if uv.shape!=g['uv'].shape:raise ValueError('Mapped UV shape differs')
        mesh['uv']=uv
    export(out,mesh)
    np.savez(out/'attachments.npz',sourceAnchor=a['sourceAnchor'],effectiveTargetAnchor=effective,previousEffectiveTargetAnchor=a['effectiveTargetAnchor'],sourceOffset=offset,transportedOffset=carried,bodyRotation=R,uvBackedVertex=fixed,edgeVertex=edge,initialBodyRotationPosition=initial,constrainedBodyRotationPosition=constrained_initial,contactBeforePosition=contact_before,contactFixedVertex=contact_fixed,contactAdjustedVertex=contact_changed,**pack(clearance))
    report=dict(inputHashes={str(x):digest(x) for x in [source_path,binding_path,analysis_path]+([] if uv_path is None else [uv_path])},featureCurves=reports,uvPositionErrorMm=stats(np.linalg.norm(result[fixed]-initial[fixed],axis=1)),offsetLengthErrorMm=stats(abs(np.linalg.norm(result-effective,axis=1)-np.linalg.norm(offset,axis=1))),lineSearch=history,movementFromInitialMm=stats(np.linalg.norm(result-initial,axis=1)))
    report['transferClearance']=clearance_report
    report['contactContours']=contact_report
    report['unadjustedUvPositionErrorMm']=stats(np.linalg.norm(result[unadjusted]-initial[unadjusted],axis=1))
    report['contactAdjustedUvVertices']=int((fixed&contact_changed).sum())
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');return mesh,report


def postprocess(mesh_path,reference_path,binding_path,analysis_path,output,radius=12.,fidelity=5.,max_move=2.):
    out=Path(output)
    if out.exists():raise ValueError('Use a new postprocess output directory')
    out.mkdir(parents=True);g=dict(np.load(mesh_path));s=np.load(reference_path);a=np.load(binding_path);analysis=read_analysis(analysis_path);validate_topology(g,s)
    validate_analysis_mesh(g,analysis)
    p=s['position'];q=g['position'];t=g['triangles'];pin=a['uvBackedVertex'].astype(bool).copy()
    pin[np.asarray(analysis['reconstructionProtectedVertices'],int)]=True;pin[np.asarray(analysis['featureVertices'],int)]=True
    if 'contactFixedVertex' in a:pin|=a['contactFixedVertex']
    from garment_transfer_clearance import unpack,enforce
    clearance=unpack(a)
    if clearance is not None:pin|=clearance[2]
    L,mass,expected,low,excess,Q,rhs=curvature_system(p,t,q,a['bodyRotation'],radius,fidelity)
    free=np.flatnonzero(~pin);c=np.zeros_like(q)
    if len(free):c[free]=spsolve(Q[free][:,free].tocsc(),rhs[free])
    result,history=safe_correction(q,t,c,max_move)
    clearance_report={}
    if clearance is not None:
        w,direction,clearance_fixed=clearance
        # Cleanup's explicit feature controls remain immutable too. A conflict
        # is reported rather than weakening either attachment or clearance.
        result,clearance_report=enforce(p,t,result,w,direction,clearance_fixed|pin)
    movement=np.linalg.norm(result-q,axis=1)
    energy=lambda v:float(np.sum(mass[:,None]*((L@v-expected)/mass[:,None]-low)**2))
    g['position']=result;export(out,g)
    np.savez(out/'postprocess.npz',before=q,displacement=result-q,movementMm=movement,protectedVertex=pin,uvBackedVertex=a['uvBackedVertex'],sourceExcessCurvature=excess,lowFrequencyMorphCurvature=low)
    report=dict(inputHashes={str(x):digest(x) for x in [mesh_path,reference_path,binding_path,analysis_path]},protectedVertices=int(pin.sum()),protectedMovementMm=stats(movement[pin]),movementAllMm=stats(movement),movementFreeMm=stats(movement[free]),excessCurvatureEnergyBefore=energy(q),excessCurvatureEnergyAfter=energy(result),lineSearch=history,minimumTriangleAreaMm2=float(areas(result[t]).min()),note='Free vertices may change offset lengths; protected features remain exact. Review any analysis warnings before production use.')
    report['transferClearance']=clearance_report
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');return g,report


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='stage',required=True)
    a=sub.add_parser('analyze');a.add_argument('--source',required=True);a.add_argument('--control',required=True);a.add_argument('--materials',required=True);a.add_argument('--roles');a.add_argument('--profile-radius-mm',type=float);a.add_argument('--output',required=True)
    r=sub.add_parser('reconstruct');r.add_argument('--source',required=True);r.add_argument('--control',required=True);r.add_argument('--analysis',required=True);r.add_argument('--snapshot',required=True);r.add_argument('--assets',required=True);r.add_argument('--output',required=True);r.add_argument('--normal-input',choices=['neutral','full'],default='neutral')
    f=sub.add_parser('refit');f.add_argument('--source',required=True);f.add_argument('--bindings',required=True);f.add_argument('--analysis',required=True);f.add_argument('--mapped-uv');f.add_argument('--output',required=True)
    p=sub.add_parser('postprocess');p.add_argument('--mesh',required=True);p.add_argument('--reference',required=True);p.add_argument('--bindings',required=True);p.add_argument('--analysis',required=True);p.add_argument('--output',required=True)
    args=parser.parse_args()
    if args.stage=='analyze':
        if Path(args.output).exists():raise ValueError('Use a new analysis output file')
        result=analyze(np.load(args.source),np.load(args.control),json.loads(Path(args.materials).read_text()),None if args.roles is None else json.loads(Path(args.roles).read_text()),args.profile_radius_mm)
        save_analysis(args.output,result,args.source,args.control);print(json.dumps(result['summary'],indent=2))
    elif args.stage=='reconstruct':reconstruct(args.source,args.control,args.analysis,args.snapshot,args.assets,args.output,normal_input=args.normal_input)
    elif args.stage=='refit':print(json.dumps(refit(args.source,args.bindings,args.analysis,args.output,args.mapped_uv)[1],indent=2))
    else:print(json.dumps(postprocess(args.mesh,args.reference,args.bindings,args.analysis,args.output)[1],indent=2))



def follow_close_layers(g, flat, skin, sheets, gap_report):
    """Reapply the host's motion to thin overlapping sheets on the native mesh."""
    from compare_af_bases import closest_surface
    from gap_trial import detect
    t = g['triangles']
    x = g['position']
    labels = np.asarray(sheets)[g['sourceFace']]
    ids = np.flatnonzero(~skin)
    if not len(ids) or len(g['boundarySpacingVertex']):
        return x
    hits = ids[detect(x[t[ids]], t[ids])]
    if not len(hits):
        return x
    pairs, counts = np.unique(np.sort(labels[hits], axis=1), axis=0, return_counts=True)
    locked = np.unique(t[skin])
    y = x.copy()
    for (a,b), count in zip(pairs, counts):
        if count < 3 or a == b:
            continue
        base, layer = sorted((a,b), key=lambda i: -np.count_nonzero(labels == i))
        host = t[labels == base]
        sub = t[labels == layer]
        v = np.unique(sub)
        if np.intersect1d(v, locked).size or np.intersect1d(v, host).size:
            continue
        dist, face, bary = closest_surface(flat[v],flat[host])
        if np.median(dist) > 3. or np.median(dist) < .1:
            continue
        shift = np.einsum('ij,ijk->ik',bary,(x-flat)[host[face]])
        weight = np.clip((18.-dist)/15.,0.,1.)
        y[v] = x[v] + weight[:,None]*(flat[v]+shift-x[v])
    if np.array_equal(x,y):
        return x
    def normals(p):
        a,b,c = p[t].transpose(1,0,2)
        return np.cross(b-a,c-a)
    if not np.isfinite(y).all():
        return x
    if np.any(np.einsum('ij,ij->i', normals(y),normals(flat))<=0):
        return x
    if len(detect(y[t[ids]],t[ids])):
        return x
    gap_report['fallback'] = 'host_transfer'
    gap_report['hostBoundVertices'] = int(np.any(x!=y,axis=1).sum())
    return y


if __name__=='__main__':main()

def tie_motion(x,flat,proxy,t,spacing,protected,skin):
    # Transfer a common displacement to paired samples. Keep the source
    # separation vector, including its signed normal component.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n=len(x)
    if proxy is None:return x
    ids=np.flatnonzero(proxy!=np.arange(n))
    if not len(ids):return x
    sp=spacing["vertices"]
    a=np.r_[ids,np.repeat(sp[:,0],sp.shape[1]-1)]
    b=np.r_[proxy[ids],sp[:,1:].ravel()]
    count,key=connected_components(coo_matrix((np.ones(len(a)),(a,b)),shape=(n,n)),directed=False)
    paired=np.isin(key,key[ids])
    avg=np.zeros((count,3))
    np.add.at(avg,key,x-flat)
    avg/=np.bincount(key)[:,None]
    avg[key[protected]]=0
    avg[key[t[skin].ravel()]]=0
    y=x.copy()
    y[paired]=flat[paired]+avg[key[paired]]
    def area(z):
        l,m,r=z[t].transpose(1,0,2)
        return np.cross(m-l,r-l)
    base=area(flat)
    valid=(np.sum(area(x)*base,axis=1)>1e-10)
    for _ in range(20):
        bad=valid&(np.sum(area(y)*base,axis=1)<=1.e-10)
        if not bad.any():break
        affected=paired&np.isin(key,key[t[bad]].ravel())
        if np.array_equal(y[affected],flat[affected]):break
        y[affected]=flat[affected]
    # Limit the reconstruction displacement in matched neighborhoods if the
    # signed distance in the reconstructed face frame approaches inversion.
    keys=proxy[t]
    _,inv,cnt=np.unique(np.sort(keys,axis=1),axis=0,return_counts=True,return_inverse=True)
    inv=inv.ravel()
    left,right=np.flatnonzero(cnt[inv]==2)[np.argsort(inv[cnt[inv]==2])].reshape(-1,2).T
    other=t[right[:,None],(keys[left,:,None]==keys[right,None,:]).argmax(-1)]
    offset=flat[other]-flat[t[left]]
    def proj(z):
        normal=area(z)
        normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-14)
        return np.stack([np.einsum('ijk,ik->ij',offset,normal[ix]) for ix in (left,right)],1)
    src=proj(flat)
    affected=np.abs(src)>1e-9
    initial=y.copy()
    factor=np.ones(count)
    for iteration in range(48):
        rel=np.divide(proj(y),src,out=np.ones_like(src),where=affected)
        bad_local=(rel<.75).any((1,2))|(rel>1.25).any((1,2))
        flipped=valid&(np.sum(area(y)*base,axis=1)<=1.e-10)
        if not bad_local.any() and not flipped.any():break
        reduce=np.unique(key[t[np.r_[left[bad_local],np.flatnonzero(flipped)]]])
        factor[reduce]*=.45
        factor[factor<.0001]=0.
        # Feather the limit to neighboring vertices on both sheets.
        for _ in range(3):
            ring=key[t]
            np.minimum.at(factor,ring.ravel(),np.repeat(factor[ring].min(1)+.28,3))
        y[paired]=flat[paired]+(initial-flat)[paired]*factor[key[paired],None]
    print("Signed gap guard",iteration,int(bad_local.sum()),int(flipped.sum()),flush=True)
    print("Shared reconstruction",len(ids),"pairs",int(paired.sum()),"vertices",int(bad.sum()),"folds",flush=True)
    return y
