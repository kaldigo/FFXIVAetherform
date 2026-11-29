"""Smooth skin-normal relief and preserve panty curves under exact UV pins."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.sparse import diags,coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.ndimage import gaussian_filter1d
from reference_surface import areas,write_obj
from clean_reference import normals
from reconstruct_gear_normals import GearNormalField
from reconstruct_normal_map import run as reconstruct
from redo_two_b_offsets import OUT as V2,OLD,SNAPSHOT
from diagnose_two_b_v2 import OUT as DIAG,project_rotation
from refit_two_b_trial import operator
from review_two_b_trial import loops
from mesh_crossings import crossing_pairs
import build_hybrid_uv_map as h

OUT=Path('outputs/two-b-edge-refit-v3')
SKIN_BENDING_WEIGHT=64.

def reconstruction():
    folder=OUT/'reconstruction';folder.mkdir(parents=True,exist_ok=True);old=np.load(V2/'reconstruction/normal-map-reference.npz');source=dict(np.load(OLD/'reconstruction/source-reference.npz'));v=old['authoredCurveBaseline'];t=old['triangles'];skin=old['group']=='legs_skin'
    L,mass=operator(v,t[skin]);bending=SKIN_BENDING_WEIGHT*(L.T@diags(1/mass)@L)
    np.savez_compressed(folder/'source-reference.npz',**source);np.savez_compressed(folder/'control.npz',position=v,triangles=t,sourceFace=old['sourceFace'],sourceBarycentric=old['sourceBarycentric'])
    field=GearNormalField(source,SNAPSHOT,OLD/'assets');args=SimpleNamespace(reference=folder/'source-reference.npz',assets=OLD/'assets',output=folder,control=folder/'control.npz',position_weight=.0001,fixed_vertices=old['fixedProfileVertex'],height_regularizer=bending)
    reconstruct(args,field);g=dict(np.load(folder/'normal-map-reference.npz'))
    for key in ['authoredCurveBaseline','nativeFlatControlPosition','fixedNativeVertex','fixedProfileVertex']:g[key]=old[key]
    np.savez_compressed(folder/'normal-map-reference.npz',**g);assert np.array_equal(g['position'][g['fixedProfileVertex']],v[g['fixedProfileVertex']]);return g

def edge_constraints(source,t,groups,initial,R,uv_fixed):
    se=set(map(tuple,np.sort(t[groups=='legs_skin'][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)));ce=set(map(tuple,np.sort(t[groups=='legs_gear_1'][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)));edge=np.array(sorted(se&ce));edge=edge[source[edge].mean(1)[:,1]>850];curves=loops(edge);assert len(curves)==2 and all(len(x)==86 for x in curves)
    targets=initial.copy();reports=[];records=[]
    for curve in curves:
        v=source[curve];q=initial[curve];n=len(curve);prev=np.roll(np.arange(n),1);nxt=np.roll(np.arange(n),-1);length=np.linalg.norm(v[nxt]-v,axis=1);before=length[prev];arc=(before+length)/2
        row=np.repeat(np.arange(n),3);col=np.c_[prev,np.arange(n),nxt].ravel();value=np.c_[2/(arc*2*before),-2/(arc*2)*(1/before+1/length),2/(arc*2*length)].ravel();K=coo_matrix((value,(row,col)),shape=(n,n)).tocsr()
        D=coo_matrix((np.c_[-1/length,1/length].ravel(),(np.repeat(np.arange(n),2),np.c_[np.arange(n),nxt].ravel())),shape=(n,n)).tocsr()
        # A single size change per loop retains the original cut while
        # allowing AF's larger/smaller circumference. Curvature direction
        # comes from the coherent body-derived rotation field.
        scale=float(np.median(np.linalg.norm(q[nxt]-q,axis=1)/length));desired_curvature=scale*np.einsum('nij,nj->ni',R[curve],K@v);edge_rotation=project_rotation((R[curve]+R[curve[nxt]])/2);desired_tangent=scale*np.einsum('nij,nj->ni',edge_rotation,D@v)
        Q=100*(K.T@diags(arc)@K)+.1*(D.T@diags(length)@D)+diags(.0025*arc);rhs=100*(K.T@(arc[:,None]*desired_curvature))+.1*(D.T@(length[:,None]*desired_tangent))+.0025*arc[:,None]*q
        pinned=np.flatnonzero(uv_fixed[curve]);free=np.flatnonzero(~uv_fixed[curve]);proposed=q.copy();proposed[free]=spsolve(Q[free][:,free].tocsc(),rhs[free]-Q[free][:,pinned]@q[pinned]);assert np.array_equal(proposed[pinned],q[pinned]);targets[curve]=proposed
        error=lambda points:float(np.sqrt(np.average(np.sum((K@points-desired_curvature)**2,axis=1),weights=arc)))
        reports.append(dict(vertices=n,fixedUvVertices=len(pinned),freeVertices=len(free),loopScale=scale,curvatureErrorBefore=error(q),curvatureErrorProposed=error(proposed),maximumProposedMovementMm=float(np.linalg.norm(proposed-q,axis=1).max())))
        records.append((curve,K,desired_curvature,arc))
    return np.unique(edge),targets,reports,records

def run():
    OUT.mkdir(parents=True,exist_ok=True);paths=[V2/'reconstruction/normal-map-reference.npz',V2/'attachments.npz',DIAG/'ablations.npz',h.AF,h.VF,Path('outputs/fixed-corner-wrap-v1/mapping.npz')];hashes={str(p):h.sha(p)for p in paths}
    g=reconstruction();p=g['position'];t=g['triangles'];a=np.load(V2/'attachments.npz');R=np.load(DIAG/'ablations.npz')['bodyDerivedRotation'];fixed=a['uvBackedVertex'];source_offset=p-a['sourceAnchor'];carried=np.einsum('nij,nj->ni',R,source_offset);anchor=a['effectiveTargetAnchor'];initial=anchor+carried
    curve_ids,target,reports,records=edge_constraints(p,t,g['group'],initial,R,fixed)
    # Extend only the edge correction, keeping every UV-backed gear vertex
    # at its exact body-frame transported position, including those off-edge.
    known=fixed.copy();known[curve_ids]=True;free=np.flatnonzero(~known);pins=np.flatnonzero(known);L,mass=operator(p,t);Q=diags(mass)+15.**2*L;correction=np.zeros_like(p);correction[curve_ids]=target[curve_ids]-initial[curve_ids];correction[fixed]=0;correction[free]=spsolve(Q[free][:,free].tocsc(),-Q[free][:,pins]@correction[pins])
    rest=np.cross(initial[t[:,1]]-initial[t[:,0]],initial[t[:,2]]-initial[t[:,0]]);restlength=np.linalg.norm(rest,axis=1);rest/=restlength[:,None];history=[];result=initial.copy();accepted=0.
    for alpha in [1.,.5,.25,.125,.0625,0.]:
        trial=initial+alpha*correction;cross=np.cross(trial[t[:,1]]-trial[t[:,0]],trial[t[:,2]]-trial[t[:,0]]);bad=(np.sum(cross*rest,axis=1)<0)|(np.linalg.norm(cross,axis=1)<1e-9)
        pairs=crossing_pairs(trial[t],trial[t],self_faces=t)if not bad.any()else np.zeros((0,2),int);history.append(dict(alpha=alpha,reversedOrCollapsed=int(bad.sum()),inclusiveIntersections=len(pairs)if not bad.any()else None));print('Edge constraint check',history[-1],flush=True)
        if not bad.any()and not len(pairs):result=trial;accepted=alpha;break
    assert np.array_equal(result[fixed],initial[fixed])
    for report,(curve,K,desired,arc)in zip(reports,records):report['curvatureErrorAccepted']=float(np.sqrt(np.average(np.sum((K@result[curve]-desired)**2,axis=1),weights=arc)))
    # The correction changes only estimated attachments. The carried source
    # offset vectors stay intact, and exact UV body anchors remain unchanged.
    effective=anchor+(result-initial);effective[fixed]=anchor[fixed]
    uv=np.load(V2/'offset-refit.npz')['uv'];np.savez_compressed(OUT/'refit.npz',position=result,triangles=t,uv=uv,originalUv=g['uv'],weights=g['weights'],boneNames=g['boneNames'],group=g['group'],sourceFace=g['sourceFace'],sourceBarycentric=g['sourceBarycentric'])
    np.savez_compressed(OUT/'attachments.npz',sourceAnchor=a['sourceAnchor'],nominalTargetAnchor=a['targetAnchor'],effectiveTargetAnchor=effective,previousEffectiveTargetAnchor=anchor,sourceOffset=source_offset,transportedOffset=carried,bodyRotation=R,uvBackedVertex=fixed,edgeVertex=curve_ids,initialBodyRotationPosition=initial,edgeCorrection=accepted*correction)
    write_obj(OUT/'2B-AF-edge-preserved.obj',result,t,normals(result,t)[t],uv,g['group']);np.save(OUT/'inclusive-crossings.npy',pairs)
    report=dict(status='Body-rotation, smooth-relief and UV-fixed edge-shape review trial',inputHashes=hashes,protectedReconstructionVertices=len(g['fixedProfileVertex']),fixedUvVertices=int(fixed.sum()),edgeLoops=reports,edgeCorrectionAcceptedFraction=accepted,geometryLineSearch=history,uvGearPositionErrorMm=h.stats(np.linalg.norm(result[fixed]-initial[fixed],axis=1)),uvAttachmentMovementMm=h.stats(np.linalg.norm(effective[fixed]-anchor[fixed],axis=1)),offsetLengthErrorMm=h.stats(abs(np.linalg.norm(result-effective,axis=1)-np.linalg.norm(source_offset,axis=1))),edgeCorrectionMovementMm=h.stats(np.linalg.norm(result-initial,axis=1)),inclusiveIntersections=len(pairs),skinHeightBendingWeightMm2=SKIN_BENDING_WEIGHT,clothReliefRegularized=False,note='Exact UV-backed vertex targets take priority. Original curvature is a soft constraint between them, not an exact restoration of incompatible fixed-endpoint angles.')
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');assert all(h.sha(path)==value for path,value in hashes.items());print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':run()
