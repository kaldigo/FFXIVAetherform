"""Allow attribute placeholders only on exactly non-rendering native faces."""
import json
from pathlib import Path
import numpy as np

def inactive_direction(vertex,ids,geometric,normals,positions):
    incident=np.flatnonzero(np.any(ids==vertex,axis=1))
    if not len(incident) or np.any(geometric[incident]!=0):
        raise ValueError('Source face has neither a usable normal nor geometric direction')
    valid=np.flatnonzero(np.linalg.norm(normals,axis=1)>=1e-12)
    if len(valid):
        nearest=valid[np.argmin(np.sum((positions[valid]-positions[vertex])**2,axis=1))]
        return normals[nearest].copy()
    # No surface exists here. This attribute is only a unit-array placeholder;
    # exact-zero-area primitives remain excluded from geometric integration.
    return np.array([0.,1.,0.])

def overlay(engine,destination,diagnostics):
    source=(Path(engine)/'runtime/refit/reference_surface.py').read_text()
    marker="            if np.linalg.norm(replacement)<1e-12:raise ValueError('Source face has neither a usable normal nor geometric direction')"
    assert source.count(marker)==1
    source=source.replace(marker,
        "            if np.linalg.norm(replacement)<1e-12:\n"
        "                from inactive_native_normals import inactive_direction, record_placeholder\n"
        "                replacement=inactive_direction(vertex,ids,geometric,vertex_normal,field(data,mesh,0)[:,:3])\n"
        "                record_placeholder(s,mesh,int(vertex))")
    Path(destination,'reference_surface.py').write_text(source)
    global _destination,_events
    _destination=Path(diagnostics);_destination.mkdir(parents=True,exist_ok=True);_events=[]

def record_placeholder(snapshot,mesh,vertex):
    _events.append(dict(sourceSha256=snapshot['sha256'],mesh=mesh['id'],vertex=vertex,exactZeroAreaOnly=True,nativeBytesModified=False))
    (_destination/'placeholder-attributes.json').write_text(json.dumps(_events,indent=2))
