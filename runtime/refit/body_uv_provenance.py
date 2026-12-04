"""Verified native/donor evidence for the complete paired body map."""
import hashlib,json
from functools import lru_cache
from pathlib import Path
import numpy as np


@lru_cache(maxsize=1)
def resource():
    return json.loads(Path(__file__).with_name('body-uv-provenance.json').read_text())


def confidence_for(atlas):
    if 'bodyUvConfidence' in atlas:confidence=np.asarray(atlas['bodyUvConfidence'])
    else:
        data=resource()
        for key,identity in data['identity'].items():
            if key not in atlas:return None
            value=np.ascontiguousarray(atlas[key])
            if list(value.shape)!=identity['shape'] or value.dtype.str!=identity['dtype'] or hashlib.sha256(value.tobytes()).hexdigest()!=identity['sha256']:return None
        confidence=np.asarray(data['confidenceClass'],np.uint8)
    if confidence.dtype.kind not in ('i','u') or confidence.shape!=(len(atlas['mappedPosition']),) or not np.isin(confidence,[0,1,2,3]).all():raise ValueError('Invalid body correspondence provenance')
    return confidence


def trusted_points(atlas,face,bary):
    confidence=confidence_for(atlas)
    if confidence is None:return None
    result=np.zeros(len(face),bool);valid=face>=0
    result[valid]=((confidence[atlas['bodyTriangles'][face[valid]]]<2)|(abs(bary[valid])<1e-8)).all(1)
    return result
