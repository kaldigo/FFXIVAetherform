"""Review whole zones separately from their behavioural hypotheses."""
import colorsys
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from surface_diagnostics import raster
from scipy.ndimage import binary_erosion


def carrier_outline(tile,picked,selected_faces,labels,zones):
    valid=picked>=0;mask=np.zeros(picked.shape,bool);is_carrier=np.array([z['model']=='carrier-relative' for z in zones]);mask[valid]=is_carrier[labels[selected_faces[picked[valid]]]]
    boundary=mask&~binary_erosion(mask);rgb=np.array(tile);rgb[boundary]=[190,116,223]
    return Image.fromarray(rgb)


def render(folder):
    folder=Path(folder);report=json.loads((folder/'analysis.json').read_text());data=np.load(folder/'zones.npz');p,t=data['position'],data['triangles'];labels=data['zone'];tri=p[t]
    model_colors={'body-relative':[86,174,227],'supported-sheet':[236,189,79],'articulated-shell':[93,195,171],'skin':[230,157,137]}
    zone_colors=np.array([np.array(colorsys.hsv_to_rgb((i*.61803398875)%1,.5,.9))*255 for i in range(len(report['zones']))])
    face_colors=np.array([model_colors.get(z.get('effectiveModel',z['model']),[140,140,150]) for z in report['zones']]);safe=np.maximum(labels,0)
    sheet=Image.new('RGB',(1200,1660),'#18202a');draw=ImageDraw.Draw(sheet);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21);small=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',18)
    selected=labels>=0
    for col,(title,colors) in enumerate([('Coherent source zones',zone_colors[safe]),('Selected structural hypotheses',face_colors[safe])]):
        for row,view in enumerate(['front','back','side']):
            axes=[2,1] if view=='side' else [0,1];low=tri[:,:,axes].min((0,1));high=tri[:,:,axes].max((0,1));pad=np.maximum((high-low)*.04,3.);bounds=(low[0]-pad[0],high[0]+pad[0],low[1]-pad[1],high[1]+pad[1])
            if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
            tile,picked,_=raster(tri[selected],view,bounds,(600,440),face_colors=colors[selected])
            if col==1:tile=carrier_outline(tile,picked,np.flatnonzero(selected),labels,report['zones'])
            sheet.paste(tile,(col*600,row*480+40));draw.text((col*600+12,row*480+8),view.title()+' / '+title,font=font,fill='white')
    for i,(name,color) in enumerate(model_colors.items()):
        x=14+i*300;draw.rectangle((x,1455,x+20,1475),fill=tuple(color));draw.text((x+28,1451),name,font=small,fill='white')
    draw.text((14,1495),f"{len(report['zones'])} source zones including separate details; {len(report.get('attachmentFeatures',[]))} attachment features/candidates.",font=small,fill='white')
    draw.text((14,1530),'Native source geometry, no AF size, no old polygon behaviour labels, no refit.',font=small,fill='white')
    draw.text((14,1560),'Purple rim: carrier-relative detail, coloured by its driver. Carrier IDs and evidence are saved.',font=small,fill='white')
    draw.text((14,1590),'Zone IDs, competing models, support coordinates and probe results are saved separately.',font=small,fill='white');sheet.save(folder/'zones.png')
    supports=Image.new('RGB',(1800,530),'#18202a');sd=ImageDraw.Draw(supports)
    for col,view in enumerate(['front','back','side']):
        axes=[2,1] if view=='side' else [0,1];depth=0 if view=='side' else 2;sign=-1 if view=='back' else 1
        low=tri[:,:,axes].min((0,1));high=tri[:,:,axes].max((0,1));pad=np.maximum((high-low)*.04,3.);bounds=(low[0]-pad[0],high[0]+pad[0],low[1]-pad[1],high[1]+pad[1])
        if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
        tile,face,bary=raster(tri[selected],view,bounds,(600,440),face_colors=face_colors[safe][selected]*.75);td=ImageDraw.Draw(tile);visible_tri=tri[selected];scale=min(600/(bounds[1]-bounds[0]),440/(bounds[3]-bounds[2]))
        def project(point):return (300+((sign if view=='back' else 1)*point[axes[0]]-(bounds[0]+bounds[1])/2)*scale,220-(point[axes[1]]-(bounds[2]+bounds[3])/2)*scale)
        def visible(point):
            x,y=map(int,project(point))
            if not(0<=x<600 and 0<=y<440) or face[y,x]<0:return False
            z=float(bary[y,x]@visible_tri[face[y,x],:,depth])*sign
            return point[depth]*sign>=z-2.
        for zone in report['zones']:
            if zone['model']!='supported-sheet':continue
            for a,b in zone['support']['edges']:
                if visible((p[a]+p[b])/2):td.line([project(p[a]),project(p[b])],fill='#ff678b',width=3)
        for feature in report.get('attachmentFeatures',[]):
            for witness in feature.get('witnesses',[]):
                point=np.array(witness['point'])
                if visible(point):
                    x,y=project(point);td.ellipse((x-2,y-2,x+2,y+2),fill='#8bf0ac')
            for edge in feature.get('sourceEdges',[]):
                a,b=np.array(edge['points'])
                if visible((a+b)/2):td.line([project(a),project(b)],fill='#8bf0ac',width=3)
        supports.paste(tile,(col*600,40));sd.text((col*600+12,8),view.title()+' / supports and attachment evidence',font=small,fill='white')
    sd.text((14,487),'Pink: inferred support curves. Green: attachment evidence/contact candidates; proximity is not a hard fastening.',font=small,fill='white');supports.save(folder/'supports.png')
