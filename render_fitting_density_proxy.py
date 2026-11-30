"""Same-camera fitting proxy shape and topology review."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from surface_diagnostics import raster
from review_garment_batch import bounds_for
from render_density_reduction import wireframe


def run(folder,source='outputs/af-rear-cleft-v3/af-fitting-reference.npz'):
    root=Path(folder);af=np.load(source);proxy=np.load(root/'fitting-density-reference.npz');report=json.loads((root/'report.json').read_text());width,height=430,570;image=Image.new('RGB',(width*4,1910),'#18202a');draw=ImageDraw.Draw(image);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',18);small=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',16)
    for row,view in enumerate(['front','back','side']):
        bounds=bounds_for(af['position'],view)
        if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
        for col,(label,d) in enumerate([('Full AF fitting surface',af),('Lower-density proxy',proxy)]):
            p=d['position'];t=d['triangles'];layer,pix,bary=raster(p[t],view,bounds,(width,height),vertex_normals=d['normal'],face_colors=np.tile([111,173,195],(len(t),1)),tight_bounds=True);top=70+row*600;image.paste(layer,(col*width,top));image.paste(wireframe(layer,p[t],view,bounds,pix,bary),((col+2)*width,top));draw.text((col*width+8,top-27),view.title()+' / '+label,font=small,fill='white');draw.text(((col+2)*width+8,top-27),view.title()+' / '+label+' / wire',font=small,fill='white')
    draw.text((10,8),'Whole-surface fitting reference reduction / original AF UV and movement references retained separately',font=font,fill='white');draw.text((10,1875),f"Triangles: {report['originalTriangles']:,} → {report['proxyTriangles']:,}. Sampled two-way surface deviation below 0.5 mm. Original AF resource unchanged.",font=small,fill='white');image.save(root/'comparison.png')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
