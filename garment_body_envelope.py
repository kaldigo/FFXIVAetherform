"""Broad local body samples for a normal/height reference, never body edits."""
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from garment_geometry import operator
from reference_surface import unit,areas


def envelope(parameter_position,body_position,body_normal,triangles,skin,radius=12.):
    """Regularize sampled body points against broad normals on the skin chart.

    Normal-plane equations change no tangential component on a flat body, so
    a genuine gear bulge cannot become part of its own underlying body.
    """
    ids,inverse=np.unique(triangles[skin],return_inverse=True);t=inverse.reshape(-1,3)
    q=parameter_position[ids];p=body_position[ids];n=unit(body_normal[triangles[skin]].mean(1));area=areas(q[t]);_,mass=operator(q,t)
    columns=[];rows=[];values=[];count=0
    for i,j in [(0,1),(1,2),(2,0)]:
        a=t[:,i];b=t[:,j];weight=np.sqrt(area/np.maximum(np.sum((q[b]-q[a])**2,axis=1),1e-8))
        columns.append(np.c_[a[:,None]*3+np.arange(3),b[:,None]*3+np.arange(3)].ravel())
        rows.append(np.repeat(np.arange(len(t))+count,6));values.append(np.c_[-n*weight[:,None],n*weight[:,None]].ravel());count+=len(t)
    C=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(columns))),shape=(count,len(ids)*3)).tocsr()
    fidelity=np.repeat(mass/radius**2,3);Q=C.T@C+diags(fidelity)
    solved=spsolve(Q.tocsc(),fidelity*p.ravel()).reshape(-1,3)
    out=body_position.copy();out[ids]=solved
    return out,dict(maximumBodySampleCorrectionMm=float(np.linalg.norm(solved-p,axis=1).max()),p95BodySampleCorrectionMm=float(np.percentile(np.linalg.norm(solved-p,axis=1),95)),bodyEnvelopeRadiusMm=radius)
