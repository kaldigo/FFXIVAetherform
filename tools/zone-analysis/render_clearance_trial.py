"""Matched before/after saved clearance diagnostics."""
import argparse
from review_acceptance_regions import *

def main(output):
    folder=Path(output);cases=[]
    for dest in folder.iterdir():
        if not (dest/'clearance.json').exists():continue
        case=dest.name;old=INPUT/case/'medium/zone-candidate/mesh.npz';mesh=np.load(old);p=mesh['position'];q=np.load(dest/'zone-candidate/mesh.npz')['position'];t=mesh['triangles'];prepared=BASE/'zone-constraint-refits-v5'/case/'prepared-source';report=json.loads((prepared/'zones.json').read_text());fz=np.load(prepared/'constraint-graph.npz')['faceZone'];skin=np.array([report['zones'][z].get('effectiveModel',report['zones'][z]['model'])=='skin' for z in fz]);colors=np.where(skin[:,None],[[96,169,189]],[[219,181,101]])
        audit=json.loads((dest/'clearance.json').read_text());delta=np.linalg.norm(q-p,axis=1);strength=np.clip(delta[t].mean(1)/max(delta.max(),1e-9),0,1);heat=np.c_[70+185*strength,100-40*strength,160-120*strength]
        sheet=Image.new('RGB',(1260,1240),'#18202a');draw=ImageDraw.Draw(sheet)
        data=json.loads((OUT/case/'diagnostics.json').read_text());region=6 if case=='holy-rainbow' else 1;f=next(r for r in data['regions'] if r['id']==region)['denseFaces'];verts=np.unique(t[f]);N=[normals(v,t)[t] for v in [p,q]]
        for row,view in enumerate(['front','back','side']):
            axes=[2,1] if view=='side' else [0,1];v=np.r_[p[verts],q[verts]];lo=v[:,axes].min(0);hi=v[:,axes].max(0);centre=(lo+hi)/2;span=max(float((hi-lo).max())+20,40);bounds=(centre[0]-span/2,centre[0]+span/2,centre[1]-span*.45,centre[1]+span*.45)
            if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
            for col,position in enumerate([p,q,q]):
                image,_,_=raster(position[t],view,bounds,(420,350),vertex_normals=N[min(col,1)],face_colors=heat if col==2 else colors);sheet.paste(image,(col*420,row*390+35));draw.text((col*420+8,row*390+7),view+' / '+['Previous','Local clearance','Movement heatmap'][col],font=FONT,fill='white')
        draw.text((12,1175),f'{case}: new skin/clothing intersections {audit["initialNovelSkinClothPairs"]} -> {audit["remainingNovelSkinClothPairs"]}; maximum movement {audit["maximumMovementMm"]:.3f} mm.',font=FONT,fill='white')
        draw.text((12,1203),f'Skin/UV anchors fixed. Estimated support roots: up to {audit["rootMovementMm"]:.3f} mm. Heatmap blue = zero; red = maximum. Maps OFF.',font=FONT,fill='white');sheet.save(dest/'comparison.png');cases.append(case)
    (folder/'index.html').write_text('<!doctype html><meta charset="utf-8"><style>body{background:#18202a;color:white;font:18px system-ui}img{max-width:100%}</style><h1>Local clothing clearance trials</h1>'+''.join(f'<h2>{case}</h2><img src="{case}/comparison.png">' for case in cases),encoding='utf-8')

if __name__=='__main__':
    args=argparse.ArgumentParser();args.add_argument('--output',required=True);main(args.parse_args().output)
