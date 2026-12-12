"""Regression checks for the common native overlap in the V4 worker."""
import unittest
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime" / "refit"))
from v4_overlap import refine, emit


def layers(gap):
    outer = np.array([[0.,0.,0.],[20.,0.,0.],[0.,20.,0.]])
    inner = outer[[0,2,1]] - [0,0,gap]
    source = np.stack([outer,inner])
    # The lining has a midpoint on an edge the outer face has not split.
    pos = np.vstack((outer,inner,inner[:2].mean(0)))
    tri = np.array([[0,1,2],[3,6,5],[6,4,5]])
    parent = np.array([0,1,1])
    bary = np.eye(3)[[0,1,2,0,1,2,0]]
    bary[-1] = [.5,.5,0.]
    mesh = dict(position=pos,flatPosition=pos,triangles=tri,sourceFace=parent,
                sourceBarycentric=bary[tri],uv=pos[tri,:2]/20,sourcePosition=source,
                sourceWeights=np.ones((2,3,1)),sourceNormal=np.zeros_like(source),
                sourceGroups=np.array([1,2]))
    zones = dict(zones=[dict(id=i,sourceFaces=[i]) for i in range(2)])
    groups = [dict(host_zones=[0],follower_zones=[1])]
    return mesh,zones,groups


class OverlayTests(unittest.TestCase):
    def test_same_edges_and_signed_gap(self):
        for gap in (.25,.003):
            mesh,zones,groups=layers(gap)
            new,stats=refine(mesh,zones,groups)
            self.assertEqual(stats["matched_triangles"],2)
            self.assertEqual(stats["added_faces"],1)
            tri=new["triangles"]
            owner=new["overlayOwner"]
            points=new["sourceBarycentric"]@mesh["sourcePosition"][new["sourceFace"]]
            np.testing.assert_allclose(points,new["position"][tri],atol=1e-9)
            np.testing.assert_allclose(points[:,:,:2]/20,new["uv"],atol=1e-9)
            host=tri[new["sourceFace"]==0]
            lining=tri[new["sourceFace"]==1]
            self.assertEqual(sorted(map(sorted,host)),sorted(map(sorted,owner[lining])))
            handoff=dict(preserve_above_source_y_mm=50.,full_drape_below_source_y_mm=30.)
            moved=mesh["position"].copy()
            moved[:3,2]+=10.
            output=emit(new,mesh,moved,dict(drape=dict(automaticHandoff=handoff)))
            np.testing.assert_allclose(output[lining,2],10.-(gap if gap>=.01 else 0.))

    def test_unpaired_and_disjoint_keep_topology(self):
        mesh,zones,groups=layers(10.)
        for selected in ([],groups):
            out,stats=refine(mesh,zones,selected)
            self.assertIs(out,mesh)
            if selected:
                self.assertIn("skipped",stats)

    def test_incomplete_overlap_skips_whole_group(self):
        mesh,zones,groups=layers(.2)
        mesh["sourcePosition"]=np.concatenate([mesh["sourcePosition"],mesh["sourcePosition"][1:]+100.])
        zones["zones"][1]["sourceFaces"].append(2)
        out,stats=refine(mesh,zones,groups)
        self.assertIs(out,mesh)
        self.assertEqual(stats["covered_faces"],1)


if __name__=="__main__":
    unittest.main()

