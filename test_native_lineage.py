import unittest
import numpy as np
from native_lineage import face_domains


class NativeLineageTests(unittest.TestCase):
    def test_lod1_shapes_do_not_lock_lod0_and_submesh_identity_is_retained(self):
        mesh=dict(indexCount=6,startIndex=0,subMeshStart=0,subMeshCount=2)
        snapshot={'tables':dict(
            SubMeshes=[dict(IndexOffset=0,IndexCount=3),dict(IndexOffset=3,IndexCount=3)],
            Shapes=[dict(ShapeMeshStartIndex=[0,1,1],ShapeMeshCount=[1,1,0])],
            ShapeMeshes=[dict(MeshIndexOffset=0,ShapeValueOffset=0,ShapeValueCount=1),dict(MeshIndexOffset=0,ShapeValueOffset=1,ShapeValueCount=1)],
            ShapeValues=[dict(BaseIndicesIndex=1),dict(BaseIndicesIndex=4)])}
        result=face_domains(snapshot,[mesh])
        np.testing.assert_array_equal(result['sourceSubmesh'],[0,1])
        np.testing.assert_array_equal(result['sourceShapeFace'],[0,-1])

    def test_uncovered_submesh_faces_are_rejected(self):
        snapshot={'tables':dict(SubMeshes=[dict(IndexOffset=0,IndexCount=3)],Shapes=[],ShapeMeshes=[],ShapeValues=[])}
        with self.assertRaisesRegex(ValueError,'cover'):
            face_domains(snapshot,[dict(indexCount=6,startIndex=0,subMeshStart=0,subMeshCount=1)])

if __name__=='__main__':unittest.main()
