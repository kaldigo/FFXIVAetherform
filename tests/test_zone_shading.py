"""Fresh garment normals preserve original smoothing and material domains."""
import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'runtime/refit'))
from garment_shading import corner_normals

class Shading(unittest.TestCase):
    def test_authored_clothing_normals_survive_without_skin_override(self):
        p,s=self.fixture();s['position']=p;s['sourceNormal'][0]=[0,1,0];s['sourceNormal'][1]=[1,0,0]
        n=corner_normals(s,p,np.array([True,False]))
        np.testing.assert_allclose(n[0],np.tile([0,1,0],(3,1)))
        np.testing.assert_allclose(n[1],np.tile([0,1,0],(3,1)))

    def test_authored_normals_follow_rotation_and_anisotropic_deformation(self):
        p,s=self.fixture();s['position']=p;s['sourceNormal'][:]=np.array([1.,1,1])/np.sqrt(3)
        transform=np.array([[0.,-2,0],[3,0,0],[0,0,1.]])
        q=p@transform.T+[3,8,2];n=corner_normals(s,q,np.ones(2,bool))
        # Each triangle's normal-axis scale uses area to complete its tangent map.
        expected=np.array([-1/2,1/3,1/np.sqrt(6)]);expected/=np.linalg.norm(expected)
        np.testing.assert_allclose(n[0,2],expected,atol=1e-10)

    def fixture(self):
        p=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]]);t=np.array([[0,1,2],[0,3,1]])
        s=dict(triangles=t,sourceFace=np.arange(2),sourceBarycentric=np.repeat(np.eye(3)[None],2,0),sourceNormal=np.tile([0.,0,1],(2,3,1)),sourceMaterial=np.array([0,1]),sourceMesh=np.zeros(2,int))
        return p,s

    def test_material_boundary_does_not_average_skin_and_clothing_normals(self):
        p,s=self.fixture();n=corner_normals(s,p)
        np.testing.assert_allclose(n[0],np.tile([0,0,1],(3,1)));np.testing.assert_allclose(n[1],np.tile([0,1,0],(3,1)))

    def test_authored_sharp_edge_stays_split_within_one_material(self):
        p,s=self.fixture();s['sourceMaterial'][:]=0;s['sourceNormal'][1]=[0,1,0];n=corner_normals(s,p)
        np.testing.assert_allclose(n[0,0],[0,0,1]);np.testing.assert_allclose(n[1,0],[0,1,0])

    def test_original_smooth_domain_still_smooths_across_faces(self):
        p,s=self.fixture();s['sourceMaterial'][:]=0;n=corner_normals(s,p)
        np.testing.assert_allclose(n[0,0],[0,1/np.sqrt(2),1/np.sqrt(2)]);np.testing.assert_allclose(n[0,0],n[1,0])

if __name__=='__main__':unittest.main()
