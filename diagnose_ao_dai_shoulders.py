"""Trace Ao Dai shoulder peaks without modifying reconstruction or refit assets."""
import json
from pathlib import Path
import numpy as np
from diagnose_scorpion_reconstruction import load_stages,render_comparison
from reconstruct_gear_normals import GearNormalField
from garment_analysis import digest

BASE=Path('outputs/ao-dai-cloth-interiors-v2/run')
OUT=Path('outputs/ao-dai-shoulder-diagnosis-v1')


def run():
    if OUT.exists():raise ValueError('Use a new diagnostic folder')
    OUT.mkdir(parents=True);s,p,replay=load_stages(BASE);t=s['triangles'];centres=p['linear'][t].mean(1);selected=(centres[:,1]>1200)&(abs(centres[:,0])<250);cfg=json.loads((BASE.parent/'config.json').read_text());field=GearNormalField(s,cfg['snapshot'],cfg['assets']);a=json.loads((BASE/'analysis.json').read_text());final=np.load(BASE/'deformation/mesh.npz')['position'];colors=np.tile([220,180,115],(len(t),1));columns=[('Original + normals',p['linear'],'source'),('Linear geometry',p['linear'],'geometry'),('Curved scaffold',p['curved'],'geometry'),('Normal integration',p['normalIntegrated'],'geometry'),('Layer separation',p['separated'],'geometry'),('AF full refit',final,'geometry')]
    render_comparison(OUT,'shoulder-stage-comparison.png',columns,s,field,colors,selected,['front','back','side'],(400,400))
    render_comparison(OUT,'shoulder-before-after.png',[columns[0],columns[2],columns[3]],s,field,colors,selected,['front','back'],(500,400))
    ids=np.unique(t[selected]);report=dict(replayMaximumMm=replay,stages={},inputHashes={str(q):digest(q) for q in [BASE/'reconstruction/normal-map-reference.npz',BASE/'reconstruction/coupling.npz',BASE/'deformation/mesh.npz',BASE/'analysis.json']});previous=p['linear']
    for name,q in p.items():
        movement=np.linalg.norm((q-previous)[ids],axis=1);top=ids[np.argsort(movement)[-12:]];report['stages'][name]=dict(maximumMovementFromPreviousMm=float(movement.max()),p95MovementMm=float(np.percentile(movement,95)),largestMoves=[dict(vertex=int(i),positionMm=q[i].tolist(),sourcePositionMm=p['linear'][i].tolist(),movementMm=float(np.linalg.norm(q[i]-previous[i])),hard=int(i) in a['reconstructionHardVertices']) for i in top]);previous=q
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');np.savez_compressed(OUT/'shoulder-region.npz',face=selected,vertices=ids);print({k:(v['maximumMovementFromPreviousMm'],v['p95MovementMm']) for k,v in report['stages'].items()},flush=True)


if __name__=='__main__':run()
