"""Experimental source-alias contact bounds; no welding or blanket clearance relaxation."""
import json,sys
from pathlib import Path
import numpy as np

def native_positions(mesh,tolerance=1e-5):
    t=mesh['triangles'];corners=np.einsum('fci,fij->fcj',mesh['sourceBarycentric'],mesh['sourcePosition'][mesh['sourceFace']]);raw=np.zeros_like(mesh['position']);count=np.bincount(t.ravel(),minlength=len(raw));np.add.at(raw,t.ravel(),corners.reshape(-1,3));raw/=np.maximum(count,1)[:,None]
    spread=np.zeros(len(raw));np.maximum.at(spread,t.ravel(),np.linalg.norm(corners-raw[t],axis=2).ravel())
    return raw,(count>0)&(spread<=tolerance)

def restore_alias_bounds(data,raw,valid,tolerance=1e-5):
    if data is None:return data,[]
    C,b,*extra=data;C=C.tocsr(copy=True);C.eliminate_zeros();changed=[];bound=b.copy()
    row_ids=np.repeat(np.arange(len(b)),np.diff(C.indptr));vertex_ids=C.indices//3
    if not len(vertex_ids):return (C,bound,*extra),changed
    first=np.r_[True,(vertex_ids[1:]!=vertex_ids[:-1])|(row_ids[1:]!=row_ids[:-1])]
    counts=np.bincount(row_ids[first],minlength=len(b));candidates=np.flatnonzero((b>0)&(counts==2))
    if len(candidates):
        a=vertex_ids[C.indptr[candidates]];z=vertex_ids[C.indptr[candidates+1]-1]
        keep=valid[a]&valid[z]&(np.linalg.norm(raw[a]-raw[z],axis=1)<=tolerance);candidates=candidates[keep]
    for row in candidates:
        start,end=C.indptr[row:row+2];columns=C.indices[start:end];values=C.data[start:end];vertices=np.unique(columns//3)
        if len(vertices)!=2 or not valid[vertices].all() or np.linalg.norm(raw[vertices[0]]-raw[vertices[1]])>tolerance:continue
        # A two-point separation row must have equal and opposite spatial
        # coefficients. Other rows retain their complete original targets.
        coefficients=np.zeros((2,3));np.add.at(coefficients,(np.searchsorted(vertices,columns//3),columns%3),values)
        if np.linalg.norm(coefficients.sum(0))>1e-10*max(1.,np.linalg.norm(coefficients)):continue
        bound[row]=0.;changed.append((int(vertices[0]),int(vertices[1]),int(row),float(b[row])))
    return (C,bound,*extra),changed

def install(mesh_path,output):
    import zone_layers,zone_skin_clearance,zone_adaptive_contacts,zone_final_acceptance
    mesh=dict(np.load(mesh_path));raw,valid=native_positions(mesh);out=Path(output);out.mkdir(exist_ok=True);stats={};pairs={}
    def record(label,changed):
        stats[label]=stats.get(label,0)+len(changed)
        for a,b,row,bound in changed:
            pairs[(a,b)]=dict(vertices=[a,b],rawGapMm=float(np.linalg.norm(raw[a]-raw[b])),reconstructedGapMm=float(np.linalg.norm(mesh['position'][a]-mesh['position'][b])),maximumRemovedInventedBoundMm=max(bound,pairs.get((a,b),{}).get('maximumRemovedInventedBoundMm',0.)))
        (out/'audit.json').write_text(json.dumps(dict(sourceNativeCoincidenceToleranceMm=1e-5,changedRowCalls=stats,uniqueAliasPairs=len(pairs),pairs=list(pairs.values()),geometryWelded=False,uvOrWeightsChanged=False,independentNonzeroSourceGapsRelaxed=False),indent=2))
    def wrap(original,label):
        def call(p,t,*args,**kwargs):
            if p.shape!=mesh['position'].shape or not np.array_equal(t,mesh['triangles']):raise ValueError('Alias evidence belongs to another prepared source')
            result=original(p,t,*args,**kwargs) if label=='layer_rows' else original(p,*args,**kwargs)
            result,changed=restore_alias_bounds(result,raw,valid)
            if changed:record(label,changed)
            return result
        return call
    # Contact builders take (p,q,t,...), unlike layer_rows (p,t,q,...).
    replacements={}
    old=zone_layers.layer_rows;replacements[old]=wrap(old,'layer_rows')
    for name in ['contact_rows','source_contact_rows']:
        original=getattr(zone_adaptive_contacts,name)
        def contact(p,q,t,*args,_original=original,_name=name,**kwargs):
            if p.shape!=mesh['position'].shape or not np.array_equal(t,mesh['triangles']):raise ValueError('Alias evidence belongs to another source')
            result,changed=restore_alias_bounds(_original(p,q,t,*args,**kwargs),raw,valid)
            if changed:record(_name,changed)
            return result
        replacements[original]=contact
    for module in [zone_layers,zone_skin_clearance,zone_adaptive_contacts,zone_final_acceptance]:
        for name,value in list(vars(module).items()):
            if callable(value) and value in replacements:setattr(module,name,replacements[value])
    record('installation',[])
