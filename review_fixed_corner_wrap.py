"""Full-body and close-up grid views of the fixed-corner surface wrap."""
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import build_hybrid_uv_map as h
import wrap_remaining_surface as w

def grid_panel(p,t,grid,mode,view,bounds,size):
    layer,face,bary=h.raster(p[t],view,bounds,size,vertex_normals=h.safe_normals(p,t)[t]);rgb=np.array(layer);good=face>=0;fi=face[good];bc=bary[good]
    axes=[0,2]if view=='under'else[2,1]if view=='side'else[0,1]
    q=np.einsum('ni,nij->nj',bc,grid[t[fi]])[:,axes];line=(abs(q-np.rint(q))<.03).any(1)
    colors=np.tile([105,242,220],(len(fi),1));colors[(mode[t[fi]]==1).any(1)]=[235,180,100];colors[(mode[t[fi]]==2).any(1)]=[224,150,240];pix=rgb[good];pix[line]=colors[line];rgb[good]=pix
    return Image.fromarray(rgb)

def run():
    m=np.load(w.OUT/'mapping.npz');old=np.load(w.SOURCE);af=np.load(h.AF);vf=np.load(h.VF);p=m['mappedPosition'];t=m['triangles'];mode=m['mode'];grid=m['testGrid'];font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',23)
    im=Image.new('RGB',(1860,1200),'#18202a');draw=ImageDraw.Draw(im)
    for x,width,view,title,bounds in [(0,700,'front','Wrapped mesh / front',(-490,490,120,1470)),(700,700,'back','Wrapped mesh / back',(-490,490,120,1470)),(1400,460,'side','Wrapped mesh / side',(-160,160,120,1470))]:
        im.paste(grid_panel(p,t,grid,mode,view,bounds,(width,1070)),(x,50));draw.text((x+15,12),title,font=font,fill='white')
    draw.text((15,1130),'20 mm source grid: cyan mapped corners / gold wrapped gaps / purple wrapped crotch.',font=font,fill='white')
    draw.text((15,1166),'All 9,057 native/donor pins fixed. Original AF topology and model UVs retained. Normals recalculated.',font=font,fill='white');im.save(w.OUT/'full-mesh-test-grid.png')
    h.OUT=w.OUT;h.render(af,vf,p,old['mappedPosition'],grid,mode,previous_label='Before final local wrap',current_label='Fixed-corner wrap')
    # The same local wrap, shown without the grid, for detecting shading/shape defects.
    im=Image.new('RGB',(1400,1120),'#18202a');draw=ImageDraw.Draw(im)
    for col,view in enumerate(['front','back']):
        layer,_,_=h.raster(p[t],view,(-490,490,120,1470),(700,1050),vertex_normals=h.safe_normals(p,t)[t]);im.paste(layer,(700*col,45));draw.text((col*700+15,10),'Wrapped surface / '+view,font=font,fill='white')
    im.save(w.OUT/'full-mesh-surface.png')
    import remap_aligned_corners as bindings
    bindings.OUT=w.OUT;bindings.write_bindings_csv()

if __name__=='__main__':run()
