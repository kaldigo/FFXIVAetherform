"""Isolated front-panel ablations of texture evidence and native point pins."""
import json,contextlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from reconstruct_normal_map import integrate_height
from reconstruct_gear_normals import GearNormalField
from reference_surface import unit,areas
from clean_reference import normals
from surface_diagnostics import raster
from review_garment_batch import bounds_for
from diagnose_ao_dai_dimples import BASE,OUT as DIAG

OUT=Path('outputs/ao-dai-dimple-control-probes-v1')


def measure_pin_residuals():
    """Measure a front-sheet anchor against a local quadratic continuation."""
    s=np.load(BASE/'reconstruction/normal-map-reference.npz');probe=np.load(OUT/'probes.npz');verts=probe['vertex'];t=probe['triangles'];v=probe['baseline'];tri=v[t]
    visible=np.unique(t[np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,2]>0]);front_native=visible[np.isin(verts[visible],s['fixedNativeVertex'])]
    records=json.loads((DIAG/'report.json').read_text())['sites'];positions={'scaffold':v,'current':s['position'][verts],'hard':probe['actual-texture-hard-controls'],'noTexture':probe['no-texture-hard-controls'],'relaxed':probe['actual-texture-relaxed-native-interior']};results=[]
    for site in records:
        anchor=int(front_native[np.linalg.norm(v[front_native]-site['reconstructionPositionMm'],axis=1).argmin()]);radius=np.linalg.norm(v[visible,:2]-v[anchor,:2],axis=1);ring=visible[(radius>5)&(radius<20)];row=dict(circle=site['circle'],anchorGlobalVertex=int(verts[anchor]),ringSamples=len(ring),stages={})
        for name,q in positions.items():
            xy=q[ring,:2]-q[anchor,:2];x,y=xy.T;design=np.c_[np.ones(len(ring)),x,y,x*x,x*y,y*y];coeff=np.linalg.lstsq(design,q[ring,2],rcond=None)[0]
            row['stages'][name]=dict(anchorRecessBelowRingFitMm=float(coeff[0]-q[anchor,2]),anchorMovementMm=float(np.linalg.norm(q[anchor]-v[anchor])),ringRmsResidualMm=float(np.sqrt(np.mean((design@coeff-q[ring,2])**2))))
        results.append(row)
    report=dict(method='Quadratic Z(X,Y) fit to front-sheet vertices 5–20 mm around each front-sheet native anchor. Positive recess is a pit, negative is a bump. Current XY coordinates and source-addressed ring samples; diagnostic estimator, not absolute thickness.',sites=results)
    (OUT/'front-sheet-ring-depths.json').write_text(json.dumps(report,indent=2)+'\n');return report


def run():
    if OUT.exists():raise ValueError('Use a new output directory')
    OUT.mkdir(parents=True);s=np.load(BASE/'reconstruction/normal-map-reference.npz');a=json.loads((BASE/'analysis.json').read_text());sites=np.load(DIAG/'sites.npz');selected=sites['selectedFace'];faces=np.flatnonzero(selected);verts,inverse=np.unique(s['triangles'][selected],return_inverse=True);t=inverse.reshape(-1,3);v=s['authoredCurveBaseline'][verts];cfg=json.loads((BASE.parent/'config.json').read_text());field=GearNormalField(s,cfg['snapshot'],cfg['assets']);parent=s['sourceFace'][selected];bary=s['sourceBarycentric'][selected];authored=field.sample(np.repeat(parent,3),bary.reshape(-1,3),False).reshape(-1,3,3);direction=np.zeros_like(v)
    for k in range(3):np.add.at(direction,t[:,k],authored[:,k]*areas(v[t])[:,None])
    direction=unit(direction);fixed=np.flatnonzero(np.isin(verts,a['reconstructionProtectedVertices']));native=np.isin(verts,s['fixedNativeVertex']);fixed_without_native=fixed[~native[fixed]];target=s['normalMapTarget'][selected];nomap=field.sample(parent,bary.mean(1),False);position={};reports={}
    for name,goal,pins in [('actual-texture-hard-controls',target,fixed),('no-texture-hard-controls',nomap,fixed),('actual-texture-relaxed-native-interior',target,fixed_without_native)]:
        print('Starting',name,flush=True)
        with (OUT/(name+'.log')).open('w') as log,contextlib.redirect_stdout(log):
            q=integrate_height(v,t,goal,np.ones(len(t),bool),direction,.0001,fixed_vertices=pins)
        position[name]=q;delta=np.linalg.norm(q-s['position'][verts],axis=1);reports[name]=dict(maximumDifferenceFromCurrentMm=float(delta.max()),siteReplayErrorsMm=[])
        for f,bc in zip(sites['face'],sites['bary']):
            local=int(np.flatnonzero(faces==f)[0]);reports[name]['siteReplayErrorsMm'].append(float(np.linalg.norm(bc@q[t[local]]-bc@s['position'][s['triangles'][f]])))
        print(name,reports[name],flush=True)
    np.savez_compressed(OUT/'probes.npz',vertex=verts,triangles=t,baseline=v,direction=direction,**position);(OUT/'report.json').write_text(json.dumps(reports,indent=2)+'\n')
    columns=[('Current reconstruction',s['position'][verts]),('Texture + hard controls',position['actual-texture-hard-controls']),('No texture + hard controls',position['no-texture-hard-controls']),('Texture + relaxed interior pins',position['actual-texture-relaxed-native-interior'])];image=Image.new('RGB',(4*440,830),'#18202a');draw=ImageDraw.Draw(image);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19);bounds=bounds_for(np.concatenate([p for _,p in columns]),'front')
    for col,(label,p) in enumerate(columns):
        layer,_,_=raster(p[t],'front',bounds,(440,700),vertex_normals=normals(p,t)[t],tight_bounds=True);image.paste(layer,(col*440,40));draw.text((col*440+6,8),label,font=font,fill='white')
    draw.text((12,750),'Diagnostic ablations only. Relaxing native interior controls is not promoted to the reconstruction policy.',font=font,fill='white');draw.text((12,780),'Open boundaries remain pinned in every probe. Same panel topology, normal strength and solve settings.',font=font,fill='white');image.save(OUT/'control-ablation-comparison.png');measure_pin_residuals()


if __name__=='__main__':run()
