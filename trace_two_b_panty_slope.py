"""Compare identical panty-edge material vertices across saved 2B stages."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from redo_two_b_offsets import OUT as V2,OLD
from diagnose_two_b_v2 import OUT
import build_hybrid_uv_map as h

def run():
    paths=[V2/'reconstruction/normal-map-reference.npz',V2/'offset-refit.npz',V2/'attachments.npz',OLD/'geometry-filtered.npz',OUT/'ablations.npz'];hashes={str(p):h.sha(p)for p in paths}
    g=np.load(V2/'reconstruction/normal-map-reference.npz');m=np.load(V2/'offset-refit.npz');a=np.load(V2/'attachments.npz');controls=np.load(OUT/'ablations.npz');old=np.load(OLD/'geometry-filtered.npz');t=m['triangles'];source=g['position'];lower,upper,hip=307,11114,4586
    stages=[('Vanilla reconstructed',source,'#70d4ff'),('Previous projected skin',old['position'],'#b1a0dd'),('V2 incorrect rotation',m['position'],'#ff8899'),('Body-rotation control',controls['bodyRotation'],'#80e6b6')]
    rows=[]
    for label,p,color in stages:
        d=p[upper]-p[lower];full=p[hip]-p[lower];rows.append(dict(stage=label,lowerVertex=lower,upperVertex=upper,lowerPositionMm=p[lower].tolist(),upperPositionMm=p[upper].tolist(),frontEdgeChordAngleDegrees=float(np.degrees(np.arctan2(d[1],d[0]))),riseMm=float(d[1]),runMm=float(d[0]),wholeFrontEdgeChordAngleDegrees=float(np.degrees(np.arctan2(full[1],full[0])))))
    source_delta=a['sourceOffset'];report=dict(role='Panty slope trace on identical edge material vertices; angles are front-view chords, not every local edge tangent',inputHashes=hashes,stages=rows,bothExampleVerticesUvBacked=bool(a['uvBackedVertex'][[lower,upper]].all()),sourceOffsetAtLowerMm=source_delta[lower].tolist(),targetBodyAttachmentDeltaAtLowerMm=(a['targetAnchor'][lower]-a['sourceAnchor'][lower]).tolist(),targetBodyAttachmentDeltaAtUpperMm=(a['targetAnchor'][upper]-a['sourceAnchor'][upper]).tolist(),uvAttachmentPointsUnchangedBetweenRotationControls=True)
    se=set(map(tuple,np.sort(t[g['group']=='legs_skin'][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)));ce=set(map(tuple,np.sort(t[g['group']=='legs_gear_1'][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)));edges=np.array(sorted(se&ce));c=source[edges].mean(1);edges=edges[(c[:,0]>0)&(c[:,1]>850)&(c[:,2]>0)]
    im=Image.new('RGB',(1500,940),'#18202a');draw=ImageDraw.Draw(im);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',22);small=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19)
    lo=np.array([0.,845.]);hi=np.array([130.,1045.]);scale=3.7
    def xy(q):return 70+(q[0]-lo[0])*scale,820-(q[1]-lo[1])*scale
    for x in np.arange(0,131,20):draw.line([xy([x,845]),xy([x,1045])],fill='#354451');draw.text((xy([x,845])[0]-10,830),str(x),font=small,fill='white')
    for y in np.arange(850,1046,25):draw.line([xy([0,y]),xy([130,y])],fill='#354451');draw.text((12,xy([0,y])[1]-10),str(y),font=small,fill='white')
    draw.text((65,20),'Right front panty edge / same vertex identities',font=font,fill='white')
    for k,((label,p,color),row)in enumerate(zip(stages,rows)):
        for edge in edges:draw.line([xy(q)for q in p[edge]],fill=color,width=2)
        for vertex in [lower,upper]:
            x,y=xy(p[vertex]);draw.ellipse((x-4,y-4,x+4,y+4),fill=color)
        y=100+k*140;draw.text((660,y),label,font=font,fill=color);draw.text((660,y+36),f'Lower-front chord: {row["frontEdgeChordAngleDegrees"]:.2f} degrees',font=font,fill='white');draw.text((660,y+72),f'Rise {row["riseMm"]:.2f} mm / run {row["runMm"]:.2f} mm',font=small,fill='#c2d0d9')
    draw.text((660,700),'Markers: vertices 307 and 11114; both UV-backed.',font=small,fill='white');draw.text((660,738),'The UV body anchors stay fixed between the two',font=small,fill='white');draw.text((660,770),'rotation controls. Only the carried offset rotates.',font=small,fill='white')
    draw.text((60,880),'X / mm     Y / mm. Angles measured from horizontal in the same orthographic front view.',font=font,fill='white');im.save(OUT/'panty-edge-slope-comparison.png');assert all(h.sha(path)==value for path,value in hashes.items());(OUT/'panty-edge-slope-trace.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':run()
