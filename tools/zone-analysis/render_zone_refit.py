"""Matched geometry-only views of a real experimental fit, including declines."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from surface_diagnostics import raster
from clean_reference import normals


def render(prepared,result_folder):
    prepared=Path(prepared);folder=Path(result_folder);source=np.load(prepared/'source.npz')
    meshes=[source,np.load(folder/'initial-body-field/mesh.npz'),np.load(folder/'zone-candidate/mesh.npz')]
    names=['Vanilla / neutral reconstruction','AF / body-derived field','AF / zone-driven candidate']
    report=json.loads((folder/'result.json').read_text());zones=json.loads((prepared/'zones.json').read_text());labels=np.load(prepared/'constraint-graph.npz')['faceZone']
    skin=np.array([zones['zones'][i].get('effectiveModel',zones['zones'][i]['model'])=='skin' for i in labels])
    colors=np.where(skin[:,None],np.array([[97,168,188]]),np.array([[219,181,101]]))
    width,height=480,440;sheet=Image.new('RGB',(width*3,1500),'#18202a');draw=ImageDraw.Draw(sheet);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19)
    for row,view in enumerate(['front','back','side']):
        axes=[2,1] if view=='side' else [0,1];points=np.concatenate([m['position'] for m in meshes]);low=points[:,axes].min(0);high=points[:,axes].max(0);pad=np.maximum((high-low)*.05,3)
        bounds=(low[0]-pad[0],high[0]+pad[0],low[1]-pad[1],high[1]+pad[1])
        if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
        for col,m in enumerate(meshes):
            p,t=m['position'],m['triangles'];tile,_,_=raster(p[t],view,bounds,(width,height),vertex_normals=normals(p,t)[t],face_colors=colors)
            sheet.paste(tile,(col*width,row*480+36));draw.text((col*width+8,row*480+8),view.title()+' / '+names[col],font=font,fill='white')
    draw.text((12,1448),report['status']+' | '+', '.join(report.get('declineReasons',[]))[:125],font=font,fill='white')
    draw.text((12,1476),'Geometry shading only; no texture normals. Same camera, scale and light per row. Existing fits unchanged.',font=font,fill='white')
    sheet.save(folder/'comparison.png')
