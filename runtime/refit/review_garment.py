"""Matched, automatically framed garment comparisons and difference maps."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from surface_diagnostics import raster,camera
from clean_reference import normals
from garment_pipeline import stats,read_analysis


def review(mesh_path,comparison_path,analysis_path,output,focus='skin'):
    out=Path(output);out.mkdir(parents=True,exist_ok=True);g=np.load(mesh_path);old=np.load(comparison_path);a=read_analysis(analysis_path);t=g['triangles'];p=g['position'];q=old['position']
    if not np.array_equal(t,old['triangles']):raise ValueError('Comparison requires matching ordered topology')
    colors=np.full((len(t),3),[220,180,115]);skin=np.asarray(a['skinFace'],int);colors[skin]=[111,173,195]
    movement=np.linalg.norm(p-q,axis=1);im=Image.new('RGB',(1800,1200),'#18202a');d=ImageDraw.Draw(im);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21)
    selection=np.unique(t[skin]) if focus=='skin' and len(skin) else np.arange(len(p))
    for row,view in enumerate(['front','back','side']):
        hor,vert,depth,sign,vertical_sign=camera(view);points=np.r_[p[selection],q[selection]];low=points[:,[hor,vert]].min(0);high=points[:,[hor,vert]].max(0);pad=np.maximum((high-low)*.05,2.);bounds=(low[0]-pad[0],high[0]+pad[0],low[1]-pad[1],high[1]+pad[1])
        for col,(title,v) in enumerate([('Saved reference',q),('Detected-feature method',p),('Difference: blue 0 / red 2 mm',p)]):
            layer,face,bc=raster(v[t],view,bounds,(600,340),vertex_normals=normals(v,t)[t],face_colors=colors)
            if col==2:
                rgb=np.array(layer);valid=face>=0;u=np.clip(np.sum(bc[valid]*movement[t[face[valid]]],axis=1)/2.,0,1);rgb[valid]=np.c_[40+215*u,80+100*(1-u),220*(1-u)+30*u].astype(np.uint8);layer=Image.fromarray(rgb)
            im.paste(layer,(col*600,row*380+35));d.text((col*600+10,row*380+7),view.title()+' / '+title,font=font,fill='white')
    d.text((12,1155),'Independent generic run; saved reference unchanged. Matched lighting and fresh geometric normals.',font=font,fill='white');im.save(out/'reference-comparison.png')
    report=dict(positionDifferenceFromReferenceMm=stats(movement),skinDifferenceFromReferenceMm=stats(movement[np.unique(t[skin])]) if len(skin) else None)
    (out/'comparison.json').write_text(json.dumps(report,indent=2)+'\n');return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mesh',required=True);p.add_argument('--comparison',required=True);p.add_argument('--analysis',required=True);p.add_argument('--output',required=True);p.add_argument('--focus',choices=['skin','full'],default='skin');a=p.parse_args()
    print(json.dumps(review(a.mesh,a.comparison,a.analysis,a.output,a.focus),indent=2))
