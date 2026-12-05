"""Reusable native-gear density calibration and actual normal-map reconstruction."""
import argparse,hashlib,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from reference_surface import load_snapshot,mesh_arrays,field,unit,weld,areas
from normal_field import NormalField,stored_frame
from normal_tessellation import refine
from reconstruct_normal_map import run as reconstruct

class GearNormalField(NormalField):
    def __init__(self,reference,snapshot,assets,load_textures=True):
        folder=Path(assets);materials=json.loads((folder/'materials.json').read_text());self.maps=[];self.textures=[];self.strength=[]
        for material in materials:
            if not load_textures:
                # Neutral reconstruction consumes authored geometry normals.
                # Texture decoding and material constants are not prerequisites.
                self.maps.append(np.full((2,2,2),.5));self.textures.append(dict(path=None));self.strength.append(0.)
                continue
            sampler=next(x for x in material['material']['ShaderPackage']['Samplers']if x['SamplerId']==0x0c5ec1f1);tex=material['textures'][sampler['TextureIndex']];path=folder/(Path(tex['decoded']).stem+'.tex')
            if load_textures:
                assert hashlib.sha256(path.read_bytes()).hexdigest()==tex['sha256']
                img=np.fromfile(folder/tex['decoded'],np.uint8).reshape(tex['height'],tex['width'],4)[...,[2,1]].astype(float)/255
            else:img=np.full((2,2,2),.5)
            self.maps.append(img);self.textures.append(tex)
            constants=np.fromfile(folder/(Path(material['path']).stem+'.constants'),'<f4');self.strength.append(float(constants[45])if material['material']['ShaderPackage']['Name']=='character.shpk'else 1.)
        s,raw,meshes=load_snapshot(snapshot);assert json.loads((folder/'model-hashes.json').read_text())['gear']==s['sha256']
        self.n=reference['sourceNormal'];self.uv=reference['sourceUv'];self.weights=reference['sourceWeights'];self.t=np.zeros_like(self.n);self.b=np.zeros_like(self.n);self.material=reference['sourceMaterial'];self.valid=np.ones(len(self.n),bool)
        for mesh in meshes:
            select=reference['sourceMesh']==mesh['id'];ix=np.frombuffer(raw,'<u2',mesh['indexCount'],mesh['indexOffset']).reshape(-1,3)
            native_n=field(raw,mesh,3)[ix,:3];packed=field(raw,mesh,6)[ix]
            if np.any(np.linalg.norm(native_n,axis=2)<1e-12):
                # Unset normals occur on zero-area native padding. They never
                # participate in integration, but keep finite corner metadata.
                n=reference['sourceNormal'][select];axis=np.eye(3)[np.argmin(abs(n),axis=2)]
                t=unit(np.cross(axis,n));b=np.cross(n,t)
                valid=(np.linalg.norm(native_n,axis=2)>1e-12).all(1)
                if valid.any():_,t[valid],b[valid]=stored_frame(native_n[valid],packed[valid])
            else:n,t,b=stored_frame(native_n,packed)
            self.t[select]=t;self.b[select]=b

def prepare(snapshot,assets,output,factor):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);s,raw,meshes=load_snapshot(snapshot);bones=s['tables']['Bones'];material_paths=[x['path']for x in json.loads((Path(assets)/'materials.json').read_text())]
    positions=[];normal=[];uv=[];weights=[];groups=[];mesh_ids=[];material_ids=[]
    for mesh in meshes:
        p,n,u,w=mesh_arrays(s,raw,mesh,bones);material=next(i for i,path in enumerate(material_paths)if Path(path).name==mesh['material'].lstrip('/'))
        positions.extend(p);normal.extend(n);uv.extend(u);weights.extend(w);groups.extend(['legs_skin'if material==0 else'legs_gear_'+str(material)]*len(p));mesh_ids.extend([mesh['id']]*len(p));material_ids.extend([material]*len(p))
    p=np.array(positions);v,t=weld(p);source=dict(sourcePosition=p,sourceNormal=np.array(normal),sourceUv=np.array(uv),sourceWeights=np.array(weights),sourceGroups=np.array(groups),sourceMesh=np.array(mesh_ids),sourceMaterial=np.array(material_ids),boneNames=np.array(bones),sourceModelHash=np.array(s['sha256']))
    # Select refinement by measured AF leg triangles per square millimetre.
    af=np.load('outputs/af-rear-cleft-v3/af-fitting-reference.npz');af_area=areas(af['position'][af['triangles'][af['group']=='legs']]).mean();surface_area=areas(p).sum();desired=surface_area/af_area*factor;lo=np.sqrt(af_area/factor);hi=6*lo;edge=np.sqrt(af_area/factor/.15);best=None
    for iteration in range(12):
        nv,nt,parent,bc=refine(v,t,edge);error=abs(len(nt)/desired-1)
        print('Gear density',iteration+1,len(nt),'target',round(desired),'relative error',round(error,5),flush=True)
        if best is None or error<best[0]:best=(error,nv,nt,parent,bc,edge)
        if error<.015:break
        if len(nt)>desired:lo=edge
        else:hi=edge
        edge=(lo+hi)/2
    error,nv,nt,parent,bc,edge=best;assert error<.03
    np.savez_compressed(output/'source-reference.npz',**source)
    np.savez_compressed(output/'control.npz',position=nv,triangles=nt,sourceFace=parent,sourceBarycentric=bc)
    (output/'density-report.json').write_text(json.dumps(dict(targetAFDensityFactor=factor,vertices=len(nv),triangles=len(nt),sourceSurfaceAreaMm2=float(surface_area),relativeDensityError=error,slots=dict(legs=dict(afMeanTriangleAreaMm2=float(af_area)))),indent=2)+'\n')
    f=GearNormalField(source,snapshot,assets)
    args=SimpleNamespace(reference=output/'source-reference.npz',assets=assets,output=output,control=output/'control.npz',position_weight=.0001)
    reconstruct(args,normal_field=f)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--snapshot',required=True);parser.add_argument('--assets',required=True);parser.add_argument('--output',required=True);parser.add_argument('--factor',type=float,default=4.);a=parser.parse_args();prepare(a.snapshot,a.assets,a.output,a.factor)
