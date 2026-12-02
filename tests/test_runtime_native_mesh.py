"""Runtime 1x emission keeps every input sample and native domain exactly."""
import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'runtime/refit'))
from native_lineage import preserve_mesh

class NativeMesh(unittest.TestCase):
    def fixture(self):
        t=np.array([[0,1,2],[2,1,3]]);p=np.array([[0.,0,0],[1,0,0],[0,1,0],[1,1,.2]])
        high=dict(triangles=t,sourceFace=np.array([1,0]),sourceMaterial=np.array([3,5]),sourceMesh=np.array([7,9]),sourceSubmesh=np.array([4,8]),sourceShapeFace=np.array([0,-1]),sourceBarycentric=np.repeat(np.eye(3)[None],2,0))
        mesh=dict(position=p,triangles=t,uv=np.arange(12).reshape(2,3,2)/12,normal=np.tile([0.,0,1],(2,3,1)),weights=np.tile([.25,.75],(2,3,1)),boneNames=np.array(['a','b']),group=np.array(['first','second']))
        return high,mesh

    def test_no_collapse_or_resampling_and_all_native_domains_survive(self):
        high,mesh=self.fixture();packed=preserve_mesh(high,mesh)
        for key in ('position','triangles','uv','normal','weights','boneNames','group'):np.testing.assert_array_equal(packed[key],mesh[key])
        np.testing.assert_array_equal(packed['sourceHighVertex'],np.arange(4))
        np.testing.assert_array_equal(packed['cornerNativeFace'],[[1,1,1],[0,0,0]])
        np.testing.assert_array_equal(packed['cornerNativeBarycentric'],high['sourceBarycentric'])
        np.testing.assert_array_equal(packed['nativeSubmesh'],[8,4]);np.testing.assert_array_equal(packed['nativeShapeDomain'],[-1,0])
        np.testing.assert_array_equal(packed['sourcePart'],[9,7]);np.testing.assert_array_equal(packed['material'],[5,3])

    def test_changed_topology_is_rejected_instead_of_repaired_by_simplification(self):
        high,mesh=self.fixture();high['triangles']=np.array([[0,2,1],[2,1,3]])
        with self.assertRaisesRegex(ValueError,'topology'):preserve_mesh(high,mesh)

if __name__=='__main__':unittest.main()
