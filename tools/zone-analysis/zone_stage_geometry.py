"""Shared geometry preparation for direct and incremental refitting."""
import numpy as np
from zone_final_acceptance import source_orientation,carrier_reference_field
from zone_layers import hard_controls
from zone_shell_coherence import conform
from zone_orientation_repair import repair


class StageGeometryError(ValueError):
    """An attempted morph stage could not preserve its finite geometry."""
    def __init__(self,message,audit=None):
        super().__init__(message)
        self.audit={} if audit is None else audit


def prepare(mesh,candidate,binding,zones,graph,solved,pairs,controls=None,exact=None):
    """Apply identical source frames, shell coupling and orientation protection."""
    p,t=mesh['position'],mesh['triangles']
    if controls is None:controls=hard_controls(t,graph['faceZone'],zones,binding['uvBackedVertex'])
    if exact is None:
        skin=np.array([zones['zones'][z].get('effectiveModel',zones['zones'][z]['model'])=='skin' for z in graph['faceZone']])
        exact=binding['uvBackedVertex'].copy();exact[np.unique(t[skin])]=True
    _,reference=source_orientation(mesh,candidate,binding,zones,graph,solved['assemblyFrame'],solved['zones'],return_reference=True)
    candidate,shell=conform(p,candidate,binding['bodyRotation'],pairs,controls,triangles=t,reference_normals=reference)
    reference=carrier_reference_field(mesh,zones,graph,reference,solved['zones'])
    candidate,orientation=repair(p,t,candidate,reference,exact)
    return candidate,reference,shell,orientation
