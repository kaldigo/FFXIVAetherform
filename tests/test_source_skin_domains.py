import unittest
import numpy as np
from source_skin_domains import register
from zone_binding import lookup


class SourceSkinDomainTests(unittest.TestCase):
    def data(self):
        triangle=np.array([[0.,0,0],[2,0,0],[0,2,0]])
        uv=np.array([[0.,0],[1,0],[0,1]])
        resources={'c0101b0001':dict(position=np.array([triangle,triangle]),uv=np.array([uv,uv+[2,0]]))}
        mesh=dict(sourceMaterial=np.array(['/mt_c0101b0001_a.mtrl']*2),sourceFace=np.arange(2))
        query=np.array([[.1,.1],[.2,.1],[.1,.2],[2.1,.1],[2.2,.1],[2.1,.2]])
        return mesh,query,resources

    def test_distinct_source_charts_keep_one_physical_point(self):
        mesh,q,resources=self.data()
        result=register(mesh,np.arange(2),q,np.array([0,1,2,0,1,2]),lookup,'ffxiv-mirrored-skin',resources)
        self.assertTrue(result['valid'].all())
        np.testing.assert_allclose(result['points'][:3],result['points'][3:],atol=1e-14)
        np.testing.assert_allclose(result['points'][:3,:2],2*q[:3])

    def test_missing_source_domain_corner_cannot_acquire_another_layout(self):
        mesh,q,resources=self.data();q[0]=[5.,5.]
        result=register(mesh,np.arange(2),q,np.arange(6),lookup,'ffxiv-mirrored-skin',resources)
        self.assertTrue(result['active'][0]);self.assertFalse(result['valid'][0])

    def test_other_materials_and_explicit_uv_conventions_remain_unchanged(self):
        mesh,q,resources=self.data();mesh['sourceMaterial'][:]=['/mt_c0201b0001_a.mtrl']*2
        self.assertIsNone(register(mesh,np.arange(2),q,np.arange(6),lookup,'ffxiv-mirrored-skin',resources))
        self.assertIsNone(register(mesh,np.arange(2),q,np.arange(6),lookup,'identity',resources))

    def test_incompatible_aliases_are_rejected(self):
        mesh,q,resources=self.data();q[3]=[2.9,.05]
        with self.assertRaisesRegex(ValueError,'aliases disagree'):
            register(mesh,np.arange(2),q,np.array([0,1,2,0,1,2]),lookup,'ffxiv-mirrored-skin',resources)
