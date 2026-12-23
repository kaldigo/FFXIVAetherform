"""Coupled surfaces must keep their identities across the export and weight passes."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from skirt_links import MovementLinks
from v4_export_layers import sync_driver


class ExportRegressionTests(unittest.TestCase):
    def test_native_skin_groups_do_not_change_driver_addresses(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"driver.npz"
            np.savez(path, group_ids=[10,20,30], tri=[[0,1,2]], faces=[42],
                     positions=np.zeros((3,3)))
            def face(i, groups):
                return dict(id=i, corners=[dict(group=k, positionMm=[k,0,0]) for k in groups])
            draws = [dict(skin=False, faces=[face(41,[7,8,9]), face(42,[10,20,30])])]
            sync_driver(path, draws)
            with np.load(path) as out:
                np.testing.assert_array_equal(out["positions"][:,0], [10,20,30])
            draws[0]["faces"][1] = face(42,[10,30,20])
            with self.assertRaisesRegex(ValueError, "addresses"):
                sync_driver(path, draws)

    def test_facing_uses_coincident_panel_instead_of_indirect_support(self):
        with TemporaryDirectory() as folder:
            surface = np.array([[0,0,0],[30,0,0],[0,30,0],[30,30,0]], float)
            x = np.vstack([surface,surface+[0,0,2],surface[:3]+[0,0,2.001]])
            t = np.array([[0,1,2],[1,3,2],[4,5,6],[5,7,6],[8,10,9]])
            pair = dict(host_sheet=0,follower_sheet=1)
            links = MovementLinks(Path(folder)/"test",t,np.array([0,0,1,1,2]),x,
                                  np.zeros(len(x),bool),SimpleNamespace(active=[pair],candidates=[]))
            links.add([2],[0],True,np.arange(8,11),t[:2],np.full(3,2.),np.zeros(3,int),np.eye(3),x)
            links.save()
            self.assertEqual(links.facings,[(0,1,2,1)])
            x[8:,2] += 5.
            links.save()
            self.assertFalse(links.facings)


    def test_paired_motion_keeps_anchors_and_requires_both_reverse_faces(self):
        from skirt_hybrid import paired_field
        from skirt_motion import pack
        p = np.array([[0.,850.,0.],[10.,850.,0.],[10.,860.,0.],[0.,860.,0.]])
        x = np.vstack([p,p[:3]+[0,0,2],p[:3]+[0,0,.01],p[:3]+[0,0,2.01]])
        labels = np.array([0,0,1,2,3])
        tri = np.array([[0,1,2],[0,2,3],[4,5,6],[7,8,9],[10,11,12]])
        facings = [(0,1,2,0),(0,1,3,1)]
        weights = np.eye(2)[[0]*4+[1]*9]
        live = np.ones(len(x),bool)
        live[[0,4]] = False
        def solve(rows):
            return paired_field(x,tri,labels,rows,weights,live,x[tri[:2]]-100.,pack)
        np.testing.assert_array_equal(solve(facings[:1]),weights)
        w = solve(facings)
        np.testing.assert_array_equal(w[~live],weights[~live])
        np.testing.assert_allclose(w.sum(1),1.)
        np.testing.assert_allclose(w[5],w[1])
        np.testing.assert_allclose(w[11],w[5])
