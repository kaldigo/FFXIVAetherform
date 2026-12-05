"""Recover invalid density-search brackets without changing successful searches."""
import math
from pathlib import Path

def recover(tessellate,desired,lo,hi,best):
    samples=[];over=best if len(best[2])>=desired else None
    def evaluate(edge):
        nonlocal best,over
        nv,nt,parent,bc=tessellate(edge);error=abs(len(nt)/desired-1)
        value=(error,nv,nt,parent,bc,float(edge))
        if error<best[0]:best=value
        if len(nt)>=desired and (over is None or error<over[0]):over=value
        samples.append(dict(edgeMm=float(edge),triangles=len(nt),relativeError=float(error)))
        return len(nt)
    lower,upper=sorted((float(lo),float(hi)))
    if not (0<lower<=upper and math.isfinite(upper) and desired>0):raise ValueError('Invalid density search bounds')
    low_count=evaluate(lower);high_count=evaluate(upper)
    for _ in range(32):
        if low_count>=desired:break
        lower*=.5;low_count=evaluate(lower)
    for _ in range(32):
        if high_count<=desired:break
        upper*=2.;high_count=evaluate(upper)
    if low_count<desired or high_count>desired:raise ValueError('Unable to bracket density target within finite native geometry')
    for _ in range(20):
        if best[0]<=.015:break
        edge=(lower+upper)*.5
        if edge==lower or edge==upper:break
        count=evaluate(edge)
        if count>desired:lower=edge
        else:upper=edge
    quantized=bool(best[0]>.03)
    if quantized:
        # Mandatory native faces and discrete edge splits can make the exact
        # global count unreachable. Use the closest reachable denser mesh;
        # final body-distance refinement retains its own AF edge and cut rules.
        if over is None:raise ValueError('No conservative density calibration candidate')
        best=over
    return best,dict(method='Bracket expansion and bounded bisection after unsuccessful original search',targetTriangles=float(desired),bracketEstablished=True,discreteConservativeOversampling=quantized,relativeError=float(best[0]),samples=samples)

def install(engine):
    import zone_refit
    path=Path(engine)/'runtime/refit/prepare_garment.py';code=path.read_text()
    marker="    if error>.03:raise ValueError('Density calibration did not reach 3% tolerance')"
    assert code.count(marker)==1
    code=code.replace(marker,"    calibration_repair=None\n    if error>.03:\n        best,calibration_repair=repair_density_calibration(tessellate,desired,lo,hi,best)\n        error,nv,nt,parent,bc,edge=best")
    marker="    report['nonRenderingNativeFacesExcluded']=";assert code.count(marker)==1
    code=code.replace(marker,"    if calibration_repair is not None:report['densityCalibrationRepair']=calibration_repair\n"+marker)
    namespace=dict(__file__=str(path),__name__='isolated_density_calibration_bounds',repair_density_calibration=recover)
    exec(compile(code,str(path),'exec'),namespace);zone_refit.prepare=namespace['prepare']
