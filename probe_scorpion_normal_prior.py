"""Diagnostic prior-strength ablation on an independent Scorpion shoulder part."""
import argparse,json
from pathlib import Path
import numpy as np
from reference_surface import areas,unit
from reconstruct_normal_map import integrate_height,error
from reconstruct_gear_normals import GearNormalField
from garment_analysis import digest
from diagnose_scorpion_reconstruction import BASE,load_stages,stats,render_comparison


def run(output):
    out=Path(output);s,positions,_=load_stages(BASE);t=s['triangles'];regions=np.load(out/'source-analysis.npz')['sourceRegion'];selected=regions==6;ids=np.unique(t[selected]);other=np.unique(t[~selected])
    if np.intersect1d(ids,other).size:raise ValueError('Ablation requires an independent component')
    remap=np.full(len(positions['linear']),-1,int);remap[ids]=np.arange(len(ids));local_t=remap[t[selected]];baseline=positions['curved'][ids];analysis=json.loads((BASE/'analysis.json').read_text());config=json.loads((BASE.parent/'config.json').read_text());field=GearNormalField(s,config['snapshot'],config['assets'])
    authored=field.sample(np.repeat(s['sourceFace'][selected],3),s['sourceBarycentric'][selected].reshape(-1,3),False).reshape(-1,3,3);direction=np.zeros_like(baseline);area=areas(baseline[local_t])
    for k in range(3):np.add.at(direction,local_t[:,k],authored[:,k]*area[:,None])
    direction=unit(direction);fixed=remap[np.intersect1d(ids,np.asarray(analysis['reconstructionProtectedVertices'],int))];target=s['normalMapTarget'][selected];valid=s['normalMapTargetValid'][selected]
    result={};report={}
    for name,weight in [('currentWeight',.0001),('strongerPrior',.01)]:
        q=integrate_height(baseline,local_t,target,valid,direction,weight,fixed_vertices=fixed);result[name]=q
        report[name]=dict(positionWeight=weight,movementFromScaffoldMm=stats(np.linalg.norm(q-baseline,axis=1)),movementFromLinearMm=stats(np.linalg.norm(q-positions['linear'][ids],axis=1)),normalError=error(q,local_t,target,valid))
    report['currentWeightReplayMaximumMm']=float(np.linalg.norm(result['currentWeight']-positions['normalIntegrated'][ids],axis=1).max())
    report['interpretation']='Controlled ablation only, not an accepted repair. Same target normal field, scalar motion directions, topology and pins; only position prior changes by 100x. PN scaffold unchanged.'
    report['inputHashes']={str(p):digest(p) for p in [BASE/'reconstruction/normal-map-reference.npz',BASE/'reconstruction/coupling.npz',BASE/'analysis.json',out/'source-analysis.npz']}
    (out/'prior-probe-report.json').write_text(json.dumps(report,indent=2)+'\n');np.savez_compressed(out/'prior-probe.npz',vertex=ids,triangles=local_t,baseline=baseline,**result)
    print(json.dumps(report,indent=2),flush=True)
    global_probe=positions['normalIntegrated'].copy();global_probe[ids]=result['strongerPrior'];skin=np.zeros(len(t),bool);skin[np.asarray(analysis['skinFace'],int)]=True;colors=np.where(skin[:,None],[111,173,195],[220,180,115]);points=positions['linear'][t[selected]];low=points.min((0,1))-15;high=points.max((0,1))+15;roi=np.all(positions['linear'][t].max(1)>=low,axis=1)&np.all(positions['linear'][t].min(1)<=high,axis=1)
    render_comparison(out,'prior-probe-comparison.png',[('Original + normal map',positions['linear'],'map'),('Current normal solve',positions['normalIntegrated'],'geometry'),('100x prior / TEST ONLY',global_probe,'geometry')],s,field,colors,roi,['front','side'],(500,420))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
