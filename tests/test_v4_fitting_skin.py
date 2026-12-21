"""Run with the packaged V4 engine and its geometry dependencies."""
import unittest
import numpy as np
from v4_skin_export import registered, project_uv
from uv_fitting_skin import cut_fitting_skin


class FittingSkinTest(unittest.TestCase):
    def setUp(self):
        self.uv = np.asarray([[[0.,0.],[1.,0.],[0.,1.]]])
        self.xyz = np.pad(self.uv, ((0,0),(0,0),(0,1)))
        self.stock = [dict(skin=True, position=self.xyz[0], uv=self.uv[0])]

    def test_match_requires_both_geometry_and_uv(self):
        self.assertTrue(registered(np.roll(self.xyz,1,axis=1),np.roll(self.uv,1,axis=1),self.stock))
        self.assertFalse(registered(self.xyz+1,self.uv,self.stock))
        self.assertFalse(registered(self.xyz,self.uv+.1,self.stock))
        self.assertFalse(registered(self.xyz[:,::-1],self.uv[:,::-1],self.stock))

    def test_interpolated_addresses(self):
        face, bary = project_uv(np.array([[.3,.5]]), self.uv)
        self.assertEqual(face[0], 0)
        np.testing.assert_allclose(bary, [[.2,.3,.5]])

    def test_cut_keeps_render_addresses_and_winding(self):
        normals = np.zeros_like(self.xyz)
        normals[:,:,2] = 1
        cut = cut_fitting_skin(self.uv*.6,self.uv,self.xyz,normals,self.uv+1,self.xyz+10)
        self.assertTrue(np.all(np.linalg.det(cut['bary'])>0))
        np.testing.assert_allclose(cut['uv'],cut['position'][:,:,:2]+1)
        np.testing.assert_allclose(cut['bary'].sum(2),1)

    def test_deep_hem_contact_keeps_exposed_neighbour(self):
        from unittest.mock import patch
        uv = np.concatenate([self.uv, 1 - self.uv])
        pos = np.pad(uv * 10, ((0,0),(0,0),(0,1)))
        cloth = np.array([[[2.,1.,-2.], [2.,4.,2.], [2.,5.,-2.]]])
        deep = np.array([[2.,3.,0.]])
        with patch('uv_fitting_skin._contact_fit', return_value=(pos, deep)) as contact:
            cut = cut_fitting_skin(uv, uv, pos, pos, uv, cloth, prior=pos+20)
        contact.assert_called_once()
        np.testing.assert_array_equal(cut['parent'], [1])
        np.testing.assert_allclose(cut['position'], pos[1:])
