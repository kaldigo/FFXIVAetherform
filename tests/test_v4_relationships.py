import unittest
from unittest.mock import patch
from pathlib import Path
import json
import tempfile
import sys

runtime = Path(__file__).resolve().parents[1] / "runtime"
sys.path[:0] = [str(runtime / "refit"), str(runtime / "shapes")]

import numpy as np
from scipy.sparse import csr_matrix
from v4_relationships import Relationships
from v4_local_contact import repair
from skirt_motion import bind_kernel, driver_rows


class RelationshipTests(unittest.TestCase):
    def graph(self, support):
        graph = Relationships(np.arange(5), {0:[0, 3], 1:[1], 2:[2]}, support, {}, [])
        graph.accept([dict(host_sheet=1, follower_sheet=3)])
        return graph

    def test_drape_and_outer_surface_may_have_opposite_directions(self):
        self.assertEqual(self.graph({1:0}).movement_edges(), [([1], [0, 3], True)])

    def test_independent_waist_anchor_survives(self):
        self.assertEqual(self.graph({0:2}).movement_edges(), [([0, 3], [2], False)])

    def test_rejected_driver_never_reappears_as_shared(self):
        graph = self.graph({0:2})
        graph.accept([])
        self.assertEqual(graph.movement_edges(), [([0, 3], [2], False)])

    def test_native_face_mapping_ignores_only_inactive_faces(self):
        graph = self.graph({})
        graph.validate_source(np.array([0, 1, -1, 3, 4]))
        with self.assertRaises(ValueError):
            graph.validate_source(np.array([1, 0, 2, 3, 4]))

    def test_retry_uses_same_source_candidates(self):
        graph = self.graph({})
        with patch("v4_shared_drape.find_pairs", return_value=[]) as find:
            graph.drape_pairs(None, None)
            graph.drape_pairs(None, None)
            find.assert_called_once()

    def test_cycle_and_self_links_are_excluded(self):
        graph = self.graph({1:2, 2:0})
        self.assertFalse(any(shared for _,_,shared in graph.movement_edges()))
        graph.accept([dict(host_sheet=0, follower_sheet=3)])
        self.assertFalse(any(shared for _,_,shared in graph.movement_edges()))

    def test_waist_and_hem_budget_survive_driver_transfer(self):
        k = csr_matrix([[1.,0.],[0.,1.],[0.,0.],[0.,.4],[0.,0.]])
        links = (np.array([3,4]),np.array([[0,1,2]]*2),np.array([[.25,.75,0]]*2))
        out = bind_kernel(k,links).toarray()
        np.testing.assert_allclose(out[3],[.1,.3])
        np.testing.assert_allclose(out.sum(1),k.toarray().sum(1))
        self.assertIs(bind_kernel(k,None),k)

    def test_writer_order_and_uv_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/'output/native'
            path.mkdir(parents=True)
            xyz = np.eye(4,3)
            np.savez(path/'skirt_drivers.npz',faces=[11,9,5],tri=[[0,1,2],[3,1,2],[3,2,0]],
                     children=[3],hosts=[[0,1,2]],bary=[[.2,.3,.5]],positions=xyz)
            order = [dict(face=i,mesh=2) for i in (5,11,9)]
            (path/'native-report.json').write_text(json.dumps(dict(faceOrder=order)))
            x = xyz[[0,1,2,3,3]]
            t = np.array([[4,2,0],[0,1,2],[3,1,2]])
            child, host, bary = driver_rows(root,2,x,t)
            np.testing.assert_array_equal(child,[3,4])
            np.testing.assert_array_equal(host,[[0,1,2]]*2)
            with self.assertRaises(ValueError):
                driver_rows(root,2,x+1,t)

    def test_clean_audit_skips_contact_setup(self):
        with patch('v4_local_contact.Contact',side_effect=AssertionError):
            x = np.zeros((1,3))
            result = repair(dict(position=x),None,None,None,None,{},dict(exterior=np.array([],int),crossings=np.empty((0,2),int)),None,{})
            self.assertIs(result[0],x)


