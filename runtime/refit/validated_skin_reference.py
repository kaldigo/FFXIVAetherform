"""Independent body-normal orientation for source-validated estimated skin.

An estimated UV address does not make a rigid source normal an accurate target
normal after a nonrigid body morph. Validate the source anchor cell first.
"""
from pathlib import Path

def overlay(engine,destination):
    source=(Path(engine)/'tools/zone-analysis/zone_final_acceptance.py').read_text()
    marker="            fraction=float(binding.get('bodyMorphFraction',1.))"
    assert source.count(marker)==1
    addition="""            if 'sourceBodyNormal' in binding and 'sourceAnchor' in binding:
                anchors=binding['sourceAnchor'][t[ids]]
                anchor_cross=np.cross(anchors[:,1]-anchors[:,0],anchors[:,2]-anchors[:,0])
                source_outward=binding['sourceBodyNormal'][t[ids]].mean(1)
                source_score=np.sum(anchor_cross*source_outward,axis=1)*np.sign(winding)
                justified=(source_score>1e-9)&(np.linalg.norm(source_outward,axis=1)>1e-8)
                if 'nativeSkinFace' in binding:justified&=~binding['nativeSkinFace'][ids]
                trusted|=justified
"""
    (Path(destination)/'zone_final_acceptance.py').write_text(source.replace(marker,addition+marker))

def install(output):
    import zone_binding,zone_refit
    import numpy as np
    from clean_reference import normals
    import json
    dest=Path(output);dest.mkdir(parents=True,exist_ok=True);original=zone_binding.bind
    def bind(mesh,analysis,atlas,*args,**kwargs):
        binding,report=original(mesh,analysis,atlas,*args,**kwargs)
        body=atlas['bodyTriangles'];normal=normals(atlas['mappedPosition'],body)
        binding['sourceBodyNormal']=np.einsum('ni,nij->nj',binding['bodyBary'],normal[body[binding['bodyFace']]])
        (dest/'reference.json').write_text(json.dumps(dict(method='Independent source and AF body-surface normals; estimated skin is eligible only when its source anchor cell preserves native outward winding',skinOrUvMoved=False),indent=2))
        return binding,report
    zone_binding.bind=bind;zone_refit.bind=bind
