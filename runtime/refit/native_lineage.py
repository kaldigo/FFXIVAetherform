"""LOD0 native draw/submesh/shape domains for reconstruction and emission."""
import numpy as np


def preserve_mesh(high,mesh):
    """Pack a 1x mesh for native emission without collapse, welding or resampling."""
    t=mesh['triangles'];p=mesh['position'];parent=high['sourceFace']
    if not np.array_equal(t,high['triangles']):raise ValueError('Native 1x export changed source topology')
    if not np.isfinite(p).all():raise ValueError('Native 1x export has nonfinite positions')
    if len(parent)!=len(t):raise ValueError('Incomplete native face lineage')
    first=np.full(len(p),-1,int);ids,corner=np.unique(t.ravel(),return_index=True);first[ids]=corner
    return dict(position=p.copy(),triangles=t.copy(),uv=mesh['uv'].copy(),normal=mesh['normal'].copy(),
                weights=mesh['weights'].copy(),boneNames=mesh['boneNames'],group=mesh['group'],
                material=high['sourceMaterial'][parent],sourcePart=high['sourceMesh'][parent],
                sourceHighVertex=np.arange(len(p)),sourceHighCorner=first,
                cornerNativeFace=np.repeat(parent[:,None],3,axis=1),
                cornerNativeBarycentric=high['sourceBarycentric'].copy(),
                nativeSubmesh=high['sourceSubmesh'][parent],nativeShapeDomain=high['sourceShapeFace'][parent])


def face_domains(snapshot,meshes):
    submeshes=[];shape_faces=[];offset=0
    shape_entries=[]
    for shape in snapshot['tables']['Shapes']:
        start=shape['ShapeMeshStartIndex'][0];count=shape['ShapeMeshCount'][0]
        shape_entries.extend(snapshot['tables']['ShapeMeshes'][start:start+count])
    for mesh in meshes:
        count=mesh['indexCount']//3;sub=np.full(count,-1,int);shape=np.full(count,-1,int)
        for sid in range(mesh['subMeshStart'],mesh['subMeshStart']+mesh['subMeshCount']):
            row=snapshot['tables']['SubMeshes'][sid];start=(row['IndexOffset']-mesh['startIndex'])//3;n=row['IndexCount']//3
            if start<0 or start+n>count:raise ValueError('Native submesh exceeds its draw')
            sub[start:start+n]=sid
        if mesh['subMeshCount'] and np.any(sub<0):raise ValueError('Native submeshes do not cover their draw')
        for entry in shape_entries:
            if entry['MeshIndexOffset']!=mesh['startIndex']:continue
            values=snapshot['tables']['ShapeValues'][entry['ShapeValueOffset']:entry['ShapeValueOffset']+entry['ShapeValueCount']]
            faces=np.unique([v['BaseIndicesIndex']//3 for v in values])
            if len(faces):
                if np.max(faces)>=count:raise ValueError('Native shape exceeds its draw')
                shape[faces]=offset+faces
        submeshes.extend(sub);shape_faces.extend(shape);offset+=count
    return dict(sourceSubmesh=np.asarray(submeshes,int),sourceShapeFace=np.asarray(shape_faces,int))
