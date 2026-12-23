import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from v4_export_layers import shared_edges, sync_driver, bind, exterior, safe_join


class LayerTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(6).reshape(2, 3)
        self.x = np.array([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.],
                           [1.,0.,0.], [0.,0.,0.], [0.,-1.,0.]])
        self.source = self.x[self.t]
        self.x[3:5, 2] = .1
        self.locked = np.zeros(6, bool)

    def join(self):
        return shared_edges(self.x, self.t, np.array([[0,1]]), self.source, self.locked)

    def test_duplicate_edge(self):
        y, groups = self.join()
        self.assertEqual(len(groups), 2)
        np.testing.assert_array_equal(y[:2], y[4:2:-1])
        self.assertTrue(safe_join(self.x, y, self.t, np.empty((0,3,3))))

    def test_isolated_corner(self):
        self.source[1,0,0] += .01
        self.assertFalse(self.join()[1])

    def test_waist_pin(self):
        self.locked[0] = True
        np.testing.assert_array_equal(self.join()[0][0], self.x[0])

    def test_face_reversal(self):
        y = self.x.copy()
        y[2,1] *= -1
        self.assertFalse(safe_join(self.x,y,self.t,np.empty((0,3,3))))

    def test_inherited_contact(self):
        self.x[3:] = [[.2,.2,-1.],[.2,.2,1.],[.8,.2,0.]]
        self.assertFalse(len(exterior(self.x,self.t,np.empty((0,3,3)),self.x[self.t])))

    def test_copy_packed_weights_and_keep_driver_ids(self):
        with TemporaryDirectory() as d:
            path = Path(d)/'skirt_groups.npz'
            np.savez(path, groups=self.t)
            weights = {i:{str(i):255} for i in range(6)}
            self.assertTrue(bind(np.arange(6),self.join()[1],weights,Path(d)))
            self.assertEqual(weights[0],weights[4])
            with np.load(path) as data:
                np.testing.assert_array_equal(data['groups'],self.t)
                self.assertEqual(data['seam_groups'][1,1],0)

    def test_sync_checks_addresses(self):
        with TemporaryDirectory() as d:
            path = Path(d)/'driver.npz'
            np.savez(path, faces=[2], tri=[[0,1,2]], positions=np.zeros((3,3)))
            cs = [dict(group=i,positionMm=p) for i,p in enumerate(self.x[:3])]
            draws = [dict(skin=False,faces=[dict(id=2,corners=cs)])]
            sync_driver(path,draws)
            with np.load(path) as data:
                np.testing.assert_array_equal(data['positions'],self.x[:3])
            cs.reverse()
            with self.assertRaises(ValueError):
                sync_driver(path,draws)

