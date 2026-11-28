"""Independently verify rear bridge geometry, attributes and normals."""
import json
from pathlib import Path
import numpy as np
from audit_envelope_normals import independently_recalculate,read_export
from reference_surface import areas
from transfer_landmarks import read_points


def run(folder='outputs/af-rear-cleft-v1'):
    out=Path(folder);d=np.load(out/'af-fitting-reference.npz');parent=np.load('outputs/af-fitting-genital-v6/af-fitting-reference.npz')
    v=d['position'];t=d['triangles'];changed=d['rearModifiedVertex']
    for k in parent.files:
        if k not in ('position','normal','modifiedVertex'):np.testing.assert_array_equal(d[k],parent[k])
    np.testing.assert_array_equal(v[~changed],parent['position'][~changed])
    np.testing.assert_array_equal(v[parent['genitalModifiedVertex']],parent['position'][parent['genitalModifiedVertex']])
    protected=(abs(parent['position'][:,0])>=40)|(parent['position'][:,1]<840)|(parent['position'][:,1]>1000)
    np.testing.assert_array_equal(v[protected],parent['position'][protected])
    nn=independently_recalculate(v,t);normal_error=float(np.linalg.norm(nn-d['normal'],axis=-1).max());assert normal_error<1e-10
    a,b,c=read_export(out/'AF-Fitting-Small-MediumB.obj');np.testing.assert_allclose(a,v,atol=1e-7);np.testing.assert_array_equal(b,t);np.testing.assert_allclose(c,nn,atol=2e-8)
    breast=np.load('outputs/af-fitting-chest-v2/af-fitting-reference.npz')['modifiedVertex']
    np.testing.assert_array_equal(d['normal'][breast[t].any(1)],parent['normal'][breast[t].any(1)])
    names,face,bary=read_points(out/'AF-Fitting.points.json');landmarks=np.load(out/'af-fitting-landmarks.npz');np.testing.assert_allclose(landmarks['position'],np.einsum('ni,nij->nj',bary,v[t[face]]),atol=1e-10)
    affected=changed[t].any(1);minimum=float(areas(v[t[affected]]).min());assert minimum>1e-8
    report=dict(nativeAttributesExact=True,acceptedFrontExact=True,outerButtAndLowerThighGapExact=True,acceptedBreastNormalsExact=True,independentNormalMaxError=normal_error,exportReplay=True,landmarks=len(names),minimumEditedTriangleAreaMm2=minimum)
    (out/'rear-cleft-independent-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',nargs='?',default='outputs/af-rear-cleft-v1');run(p.parse_args().folder)
