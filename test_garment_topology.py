"""Coincident front/back sheets retain separate geometry-normal domains."""
import unittest
import numpy as np
from garment_topology import weld_garment,native_vertex_ids
from reference_surface import weld
from clean_reference import normals


class GarmentTopologyTests(unittest.TestCase):
    def source(self,opposite_normals=True):
        p=np.array([[[0.,0,0],[1,0,0],[0,1,0]],[[0.,0,0],[0,1,0],[1,0,0]]])
        n=np.broadcast_to([0.,0,1.],p.shape).copy()
        if opposite_normals:n[1]*=-1
        return dict(sourcePosition=p,sourceNormal=n)

    def test_opposite_authored_normals_do_not_cancel(self):
        source=self.source();v,t=weld_garment(source)
        self.assertEqual(len(v),6);self.assertFalse(set(t[0])&set(t[1]));self.assertTrue(np.isfinite(normals(v,t)).all())
        sums=np.zeros_like(v);np.add.at(sums,t.ravel(),source['sourceNormal'].reshape(-1,3));self.assertTrue((np.linalg.norm(sums,axis=1)>0).all())

    def test_reversed_duplicate_faces_are_split_even_with_identical_authored_normals(self):
        v,t=weld_garment(self.source(False));self.assertEqual(len(v),6);self.assertTrue(np.isfinite(normals(v,t)).all())

    def test_ordinary_shared_surface_keeps_existing_aliases(self):
        p=np.array([[[0.,0,0],[1,0,0],[0,1,0]],[[1.,0,0],[1,1,0],[0,1,0]]]);s=dict(sourcePosition=p,sourceNormal=np.broadcast_to([0.,0,1.],p.shape));old=weld(p);new=weld_garment(s)
        np.testing.assert_array_equal(new[0],old[0]);np.testing.assert_array_equal(new[1],old[1])

    def test_native_lookup_uses_lineage_for_coincident_coordinates(self):
        v,t=weld_garment(self.source());control=dict(position=v,triangles=t,sourceFace=np.arange(2),sourceBarycentric=np.broadcast_to(np.eye(3),(2,3,3)))
        ids=native_vertex_ids(t,control,len(v));np.testing.assert_array_equal(ids,np.arange(6))

if __name__=='__main__':unittest.main()
