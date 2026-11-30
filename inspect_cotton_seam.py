"""Matched normal-on/off probes at the user's front and underside seam marks."""
import copy,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from body_motion import load_rig
from reconstruct_gear_normals import GearNormalField
from render_garment_materials import calibration,material_frames
from compare_rebuilt_material_normals import MaterialSampler
from inspect_remaining_clips import basis
from reference_surface import unit
from clean_reference import normals
from surface_diagnostics import raster

def run():
    folder=Path('outputs/cotton-contact-pose-v1/c0201e0289_dwn');s=dict(np.load(folder/'run/reconstruction/normal-map-reference.npz'));cfg=json.loads((folder/'config.json').read_text());t=s['triangles'];q=np.load('outputs/cotton-closed-spread-v1/spread-3-posed.npz')['position']
    field=GearNormalField(s,cfg['snapshot'],cfg['assets']);rig=load_rig();pose=dict(rotations={'j_asi_a_l':[0,0,20.],'j_asi_a_r':[0,0,-20.]});native,blend=rig.skin(s['sourcePosition'].reshape(-1,3),s['sourceWeights'].reshape(-1,len(s['boneNames'])),s['boneNames'],rig.world(pose,.5));native=native.reshape(-1,3,3);blend=blend.reshape(-1,3,3,3);posed=copy.copy(field)
    for k in ['n','t','b']:setattr(posed,k,unit(np.einsum('fcij,fcj->fci',blend,getattr(field,k))))
    current=MaterialSampler(s,field,material_frames(q,t,s,field,calibration(s,field))[0]);qn=normals(q,t)[t]
    marks=json.loads(Path('outputs/cotton-closed-spread-v1/marked-patches.json').read_text());im=Image.new('RGB',(2000,900),'#18202a');draw=ImageDraw.Draw(im);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19)
    draw.text((12,8),'Marked centre seam / spread pose / original normal-map strengths unchanged',font=font,fill='white')
    for row,mark in enumerate(marks):
        B=basis([0,0,1] if row==0 else [0,-1,0]);original_point=np.asarray(mark['sourceBarycentric'])@native[mark['parent']];new_point=np.array(mark['posedPointMm'])
        for col,label in enumerate(['Original / map ON','Original / map OFF','Latest AF / map ON','Latest AF / map OFF']):
            center=(original_point if col<2 else new_point)@B;bounds=(center[0]-36,center[0]+36,center[1]-29,center[1]+29)
            tri=(native if col<2 else q[t])@B;sampler=posed if col<2 else current
            def sample(f,b,sampler=sampler,B=B):return sampler.sample(f,b)@B
            ns=(posed.n if col<2 else qn)@B
            colors=np.tile([220,180,115],(len(tri),1))
            # Keep real material colors and all surfaces for occlusion.
            roles=json.loads((folder/'run/analysis.json').read_text())['materialRoles'];skin=np.array([roles[str(int(m))]['role']=='skin' for m in s['sourceMaterial']]);skin=skin if col<2 else skin[s['sourceFace']];colors[skin]=[111,173,195]
            layer,_,_=raster(tri,'front',bounds,(500,360),normal_sampler=sample if col%2==0 else None,vertex_normals=None if col%2==0 else ns,face_colors=colors,tight_bounds=True)
            im.paste(layer,(500*col,75+400*row));draw.text((500*col+8,45+400*row),mark['view'].title()+' / '+label,font=font,fill='white')
    draw.text((12,870),'Same source surface addresses. Normal-map-off columns retain geometry and use its shading normals.',font=font,fill='white');im.save('outputs/cotton-closed-spread-v1/marked-seam-on-off.png')

if __name__=='__main__':run()
