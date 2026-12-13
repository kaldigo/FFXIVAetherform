import unittest
import numpy as np
from v4_surface_review import restore_assemblies, surface_review


def fixture():
    # Four triangles per layer and a slightly smaller independent attachment.
    faces = np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
    tri = np.vstack([faces,faces+5])
    xy = np.array([[-10,-10],[10,-10],[10,10],[-10,10],[0,0]])
    rest = np.vstack([np.c_[xy, np.zeros(5)], np.c_[.8*xy, np.ones(5)]])
    mesh = dict(triangles=tri, sourceFace=np.arange(8), sourcePosition=rest[tri],
                sourceBarycentric=np.tile(np.eye(3), (8,1,1)))
    zones = dict(zones=[dict(id=10,model='supported-sheet',sourceFaces=list(range(4))),
                        dict(id=21,model='supported-sheet',sourceFaces=list(range(4,8)))],
                 detectedAssemblies=[dict(members=[21], carrier=10)])
    return mesh,zones,rest


class SurfaceReviewTests(unittest.TestCase):
    def test_buried_whole_panel_without_intersections(self):
        mesh,zones,p = fixture()
        self.assertEqual(surface_review(mesh,zones,p), [])
        p[5:,2] = -.7
        rows = surface_review(mesh,zones,p)
        panel = next(r for r in rows if r['zone']==21)
        self.assertEqual(panel['coveredBy'], [10])
        self.assertEqual(panel['estimatedAreaMm2'], 256.)
        self.assertEqual(panel['maxViewDepthMm'], .7)
        self.assertEqual(panel['visibleLossPercent'], 100.)

    def test_restore_automatic_assembly_and_leave_host(self):
        mesh,zones,p = fixture()
        before = p.copy()
        p[5:,2] = -.7
        self.assertEqual(len(restore_assemblies(mesh,zones,p)), 1)
        np.testing.assert_array_equal(p[:5], before[:5])
        self.assertTrue(np.all(p[5:,2] > 0))
        self.assertEqual(surface_review(mesh,zones,p), [])
        self.assertEqual(restore_assemblies(mesh,zones,p), [])

    def test_clean_and_unclassified_are_unchanged(self):
        mesh,zones,p = fixture()
        self.assertEqual(restore_assemblies(mesh,zones,p), [])
        zones.pop('detectedAssemblies')
        p[5:,2] = -1.
        self.assertEqual(restore_assemblies(mesh,zones,p), [])
        self.assertTrue(surface_review(mesh,zones,p))

    def test_authored_coincidence_is_not_layer_order(self):
        mesh,zones,p = fixture()
        mesh['sourcePosition'][4:,:,2] = 0
        p[5:,2] = -.5
        self.assertEqual(surface_review(mesh,zones,p), [])

    def test_slide_into_view_is_not_reversal(self):
        mesh,zones,p = fixture()
        mesh['sourcePosition'][4:,:,0] += 50
        p[5:,2] = -.5
        self.assertEqual(surface_review(mesh,zones,p), [])


if __name__ == '__main__':
    unittest.main()

