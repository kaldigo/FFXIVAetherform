import numpy as np


def face_domains(snapshot, meshes):
    submeshes = []
    shape_faces = []
    offset = 0
    shape_entries = []
    for shape in snapshot["tables"]["Shapes"]:
        start = shape["ShapeMeshStartIndex"][0]
        count = shape["ShapeMeshCount"][0]
        shape_entries.extend(snapshot["tables"]["ShapeMeshes"][start : start + count])
    for mesh in meshes:
        count = mesh["indexCount"] // 3
        sub = np.full(count, -1, int)
        shape = np.full(count, -1, int)
        for sid in range(mesh["subMeshStart"], mesh["subMeshStart"] + mesh["subMeshCount"]):
            row = snapshot["tables"]["SubMeshes"][sid]
            start = (row["IndexOffset"] - mesh["startIndex"]) // 3
            n = row["IndexCount"] // 3
            if start < 0 or start + n > count:
                raise ValueError("Native submesh exceeds its draw")
            sub[start : start + n] = sid
        if mesh["subMeshCount"] and np.any(sub < 0):
            raise ValueError("Native submeshes do not cover their draw")
        for entry in shape_entries:
            if entry["MeshIndexOffset"] != mesh["startIndex"]:
                continue
            values = snapshot["tables"]["ShapeValues"][
                entry["ShapeValueOffset"] : entry["ShapeValueOffset"] + entry["ShapeValueCount"]
            ]
            faces = np.unique([v["BaseIndicesIndex"] // 3 for v in values])
            if len(faces):
                if np.max(faces) >= count:
                    raise ValueError("Native shape exceeds its draw")
                shape[faces] = offset + faces
        submeshes.extend(sub)
        shape_faces.extend(shape)
        offset += count
    return dict(sourceSubmesh=np.asarray(submeshes, int), sourceShapeFace=np.asarray(shape_faces, int))
