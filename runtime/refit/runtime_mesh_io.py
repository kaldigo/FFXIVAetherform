"""Keep native inputs and outputs; omit unused geometry/zone OBJ previews."""
import atexit,json,sys
from pathlib import Path

def install(case):
    import reference_surface
    case=Path(case).resolve();roots=[case/'geometry',case/'zones'];original=reference_surface.write_obj;skipped=[]
    def write_obj(path,*args,**kwargs):
        resolved=Path(path).resolve()
        if any(resolved.is_relative_to(root) for root in roots):skipped.append(str(resolved));return
        return original(path,*args,**kwargs)
    for module in list(sys.modules.values()):
        if getattr(module,'write_obj',None) is original:module.write_obj=write_obj
    @atexit.register
    def audit():
        (case/'runtime-mesh-io.json').write_text(json.dumps(dict(skippedUnusedObjPreviews=skipped,nativePayloadsOrBodyInputsSuppressed=False),indent=2))
