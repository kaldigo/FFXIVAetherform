import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'runtime/refit'))
from reference_surface import mesh_arrays
from reconstruction_layer_vector import quadratic
from garment_topology import coalesce_nonrendering_aliases,weld_garment
from scipy.sparse import eye,csr_matrix


class NativePaddingTests(unittest.TestCase):
    def test_alias_tolerance_never_collapses_a_nonzero_native_triangle(self):
        p=np.array([[[0.,0.,0.],[.0001,0.,0.],[0.,1.,0.]]])
        v,t=weld_garment(dict(sourcePosition=p,sourceNormal=np.tile([0.,0.,1.],(1,3,1))))
        np.testing.assert_array_equal(v[t],p)
        self.assertGreater(np.linalg.norm(np.cross(v[t[0,1]]-v[t[0,0]],v[t[0,2]]-v[t[0,0]])),0)

    def test_padding_alias_merge_keeps_every_rendered_corner_exact(self):
        p=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,0.]])
        t=np.array([[0,1,2],[3,0,1]])
        q,u=coalesce_nonrendering_aliases(p,t)
        np.testing.assert_array_equal(q[u],p[t]);self.assertEqual(len(q),3)
        p[3]=[2.,0.,0.]
        q,u=coalesce_nonrendering_aliases(p,t)
        np.testing.assert_array_equal(q[u],p[t]);self.assertEqual(len(q),4)

    def test_unset_padding_normal_does_not_change_valid_normals_or_source(self):
        # One visible triangle and a native zero-area padding triangle.
        dtype=np.dtype([('p','<f4',3),('n','<f4',3),('uv','<f4',2),('w','u1',4),('b','u1',4)])
        v=np.zeros(4,dtype);v['p']=[[0,0,0],[1,0,0],[0,1,0],[0,0,0]]
        v['n'][:3]=[0,0,1];v['w'][:,0]=255
        ids=np.array([[0,1,2],[3,1,0]],'<u2');data=v.tobytes()+ids.tobytes()
        fields=[dict(usage=u,usageIndex=0,type=t,offset=v.dtype.fields[k][1],stride=v.dtype.itemsize) for u,k,t in [(0,'p',2),(3,'n',2),(4,'uv',1),(1,'w',8),(2,'b',5)]]
        mesh=dict(vertexCount=4,indexCount=6,indexOffset=v.nbytes,fields=fields,palette=['root'])
        p,n,uv,w=mesh_arrays({},data,mesh,['root'])
        np.testing.assert_array_equal(n[0],np.tile([0,0,1],(3,1)))
        np.testing.assert_array_equal(n[1],np.tile([0,0,1],(3,1)))
        self.assertEqual(data,v.tobytes()+ids.tobytes());self.assertTrue(np.isfinite(w).all())

    def test_vector_iteration_solves_same_constrained_minimum(self):
        # Exact minimum of x²+y² with x+y>=2, x>=0, y>=0 is (1,1).
        Q=eye(2,format='csc');C=csr_matrix([[1.,1.],[1.,0.],[0.,1.]]);b=np.array([2.,0.,0.])
        x,it,primal,dual=quadratic(Q,C,b,1e-8,6000)
        np.testing.assert_allclose(x,[1.,1.],atol=1e-7)
        self.assertLess(primal,1e-8);self.assertLess(dual,1e-8)


if __name__=='__main__':unittest.main()
