"""Synthetic supported sheets. No game files, outfit IDs or pose tuning."""
import unittest
import numpy as np
from v4_shared_drape import preserve_flare


class FlareSupportTests(unittest.TestCase):
    def setUp(self):
        heights = np.arange(990.,739.,-5.)
        angles = np.deg2rad(np.arange(-60.,61.,3.))
        y, angle = np.meshgrid(heights,angles,indexing='ij')
        radius = 140.+.22*(950.-y)
        self.axes = np.column_stack((np.sin(angle.ravel()),np.zeros(y.size),-np.cos(angle.ravel())))
        self.rest = self.axes*radius.reshape(-1,1)
        self.rest[:,1] = y.ravel()
        grid = np.arange(y.size).reshape(y.shape)
        a,b,c,d = [block.ravel() for block in (grid[:-1,:-1],grid[1:,:-1],grid[:-1,1:],grid[1:,1:])]
        tri = np.vstack([np.c_[a,b,c],np.c_[b,d,c]])
        self.mesh = dict(position=self.rest,triangles=tri)
        self.fixed = y.ravel()>=945.
        self.graph = dict(faceZone=np.zeros(len(tri),int))
        self.report = dict(hangingZones=[0],routedZones=[0])
        self.inverted = self.rest+self.axes*(24.*np.clip((y.ravel()-865.)/50.,0.,1.))[:,None]

    def support(self,x):
        return preserve_flare(self.mesh,x,self.fixed,self.graph,self.report,self.rest)

    def test_support_down_from_seat(self):
        result = self.support(self.inverted)
        np.testing.assert_array_equal(result[self.fixed], self.inverted[self.fixed])
        np.testing.assert_array_equal(result[:,1], self.rest[:,1])
        def turn(p):
            centre = abs(self.rest[:,0])<.01
            r = -p[centre,2]
            return (r[p[centre,1]==915]-r[p[centre,1]==875]).item()
        self.assertGreater(turn(self.inverted),8.)
        self.assertLess(turn(result),2.)

    def test_leave_already_flared_and_unrouted_cloth_untouched(self):
        expanded = self.rest+20.*self.axes
        self.assertIs(self.support(expanded),expanded)
        self.report['routedZones'] = []
        self.assertIs(self.support(self.inverted),self.inverted)

    def test_skip_discontinuous_span(self):
        t = self.mesh['triangles']
        self.mesh['triangles'] = t[self.rest[t,1].min(1)>=910.]
        self.graph['faceZone'] = np.zeros(len(self.mesh['triangles']),int)
        self.assertIs(self.support(self.inverted),self.inverted)
