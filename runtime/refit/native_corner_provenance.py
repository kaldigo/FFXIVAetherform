"""Supply original native corner evidence to the existing precision predicate."""
import sys
import numpy as np


class NativeCornerProvenance:
    def __init__(self,predicate,mesh):
        self.predicate=predicate
        self.triangles=np.asarray(mesh['triangles']).copy()
        self.reconstruction=np.asarray(mesh['position']).copy()
        self.native=np.asarray(mesh['nativeFlatPosition']).copy()
        self.replaced=0

    def __call__(self,source,position,triangles,pairs,raw):
        same_mesh=source.shape==self.reconstruction.shape and np.array_equal(triangles,self.triangles)
        if same_mesh and np.array_equal(source,self.reconstruction):
            source=self.native;self.replaced+=1
        return self.predicate(source,position,triangles,pairs,raw)


def install(mesh):
    import zone_contact_geometry
    original=zone_contact_geometry.native_join_mask
    wrapped=NativeCornerProvenance(original,mesh);changed=[]
    for module in list(sys.modules.values()):
        if getattr(module,'native_join_mask',None) is original:
            module.native_join_mask=wrapped;changed.append(module)
    def restore():
        for module in changed:
            if getattr(module,'native_join_mask',None) is wrapped:module.native_join_mask=original
    return wrapped,restore
