"""Synthetic supported sheets. No game files, outfit IDs or pose tuning."""
import unittest
import numpy as np
from v4_shared_drape import preserve_flare, flare_source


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

    def test_authored_curve_cannot_replace_native_flare(self):
        # The normal reconstruction can already turn inward. Its control
        # positions cannot be used to decide what vanilla did.
        tri = self.mesh['triangles']
        mesh = dict(self.mesh, flatPosition=self.inverted.copy(),
                    sourceBarycentric=np.broadcast_to(np.eye(3),(len(tri),3,3)),
                    sourcePosition=self.rest[tri], sourceFace=np.arange(len(tri)))
        original = flare_source(mesh)
        np.testing.assert_allclose(original,self.rest)
        result = preserve_flare(mesh,self.inverted,self.fixed,self.graph,self.report,original)
        self.assertGreater(self.report['flareSupportMm'],1.)
        np.testing.assert_array_equal(result[self.fixed],self.inverted[self.fixed])
        np.testing.assert_array_equal(mesh['flatPosition'],self.inverted)

    def test_subdivision_uses_original_triangle_addresses(self):
        source = np.array([[[0.,0.,0.],[0.,1.,0.],[1.,0.,0.]]])
        mesh = dict(flatPosition=np.ones((4,3)),triangles=np.array([[0,1,3],[0,3,2]]),
                    sourceFace=np.array([0,0]),sourcePosition=source,
                    sourceBarycentric=np.array([[[1,0,0],[0,1,0],[0,.5,.5]],
                                               [[1,0,0],[0,.5,.5],[0,0,1]]]))
        np.testing.assert_allclose(flare_source(mesh)[3],[.5,.5,0.])

    def test_packaged_overlay_interpolates_new_movement_addresses(self):
        from pathlib import Path
        import xml.etree.ElementTree as ET
        from v4_overlap import resample
        project = Path(__file__).resolve().parents[1]/'solver/Headless.csproj'
        modules = {Path(x.attrib['Include']).name for x in ET.parse(project).iter('RuntimeModule')}
        self.assertTrue({'v4_overlap.py','runtime_v4.py','v4_movement_export.py'} <= modules)
        mesh = dict(triangles=np.array([[0,1,2]]))
        top = dict(lineage_face=np.zeros(4,dtype=int),
                   lineage_bary=np.vstack([np.eye(3),[.5,.25,.25]]))
        offsets = np.array([[0.,0.,0.],[4.,0.,0.],[0.,0.,8.]])
        mapped = resample(mesh,top,offsets)
        np.testing.assert_array_equal(mapped[:3],offsets)
        np.testing.assert_array_equal(mapped[3],[1.,0.,2.])

    def test_hidden_reversal_cannot_push_an_outer_sheet(self):
        tri = self.mesh['triangles']
        outer = self.rest + 15.*self.axes
        rest = np.vstack((self.rest,outer))
        proposed = np.vstack((self.inverted,outer))
        labels = np.repeat([0,1],len(tri))
        mesh = dict(position=rest,triangles=np.vstack((tri,tri+len(outer))))
        report = dict(hangingZones=[0,1],routedZones=[0,1])
        result = preserve_flare(mesh,proposed,np.tile(self.fixed,2),
                                dict(faceZone=labels),report,rest)
        np.testing.assert_array_equal(result,proposed)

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
