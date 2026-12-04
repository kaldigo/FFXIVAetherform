"""Source orientation validity must not depend on a face's squared area."""
from pathlib import Path

def overlay(output):
    file=Path(output)/'zone_layers.py';code=file.read_text()
    marker='    source_projection=np.sum(reference*source_reference,axis=1) if source_reference is not None else None'
    assert code.count(marker)==1
    normalization='''    if source_reference is not None:
        # Transported source fields preserve their reference-vector lengths.
        # Unit references keep tiny valid faces in the guard and keep their
        # orientation Jacobians above an unrelated absolute numeric cutoff.
        reference_scale=1/np.maximum(np.linalg.norm(source_reference,axis=1),1e-20)
        source_reference=source_reference*reference_scale[:,None]
        if source_field is not None:
            raw_source_field=source_field
            def unit_source_field(current):return raw_source_field(current)*reference_scale[:,None]
            if hasattr(raw_source_field,'gradient'):
                def unit_source_gradient(current,faces):
                    vertices,gradient=raw_source_field.gradient(current,faces)
                    return vertices,gradient*reference_scale[faces,None,None]
                unit_source_field.gradient=unit_source_gradient
            source_field=unit_source_field
'''
    code=code.replace(marker,normalization+marker)
    marker='    source_valid=source_projection>1e-12 if source_projection is not None else None';assert code.count(marker)==1
    code=code.replace(marker,"    source_valid=((np.linalg.norm(cross(p),axis=1)>1e-9)&(source_projection>0)) if source_projection is not None else None")
    file.write_text(code)
