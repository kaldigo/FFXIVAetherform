"""Build a process-local solver overlay with certified early continuation."""
from pathlib import Path

def build(engine,output):
    engine=Path(engine);output=Path(output);output.mkdir()
    layers=(engine/'tools/zone-analysis/zone_layers.py').read_text();marker='        C.eliminate_zeros()'
    if layers.count(marker)!=1:raise ValueError('Layer guard integration contract differs')
    layers='from contact_pair_feasibility import incompatible_pair\n'+layers.replace('infeasible_stationary=False','infeasible_stationary=False;requires_smaller=False').replace(marker,marker+'\n        conflict=incompatible_pair(C,bound,p,result,initial,tolerance)\n        if conflict is not None:\n            solver_error="Incompatible contact halfspaces require a smaller morph step";requires_smaller=True\n            break').replace('stationaryInfeasibleSubproblem=infeasible_stationary)','stationaryInfeasibleSubproblem=infeasible_stationary,requiresSmallerMorphStep=requires_smaller)')
    (output/'zone_layers.py').write_text(layers)
    skin=(engine/'tools/zone-analysis/zone_skin_clearance.py').read_text();marker="        history.append(dict(pairs=len(pairs),finiteOrderDeficits=len(bad),**audit,solve=solve))"
    if skin.count(marker)!=1:raise ValueError('Contact strategy guard integration contract differs')
    (output/'zone_skin_clearance.py').write_text(skin.replace(marker,marker+'\n        if solve.get("requiresSmallerMorphStep",False):break'))
    return output
