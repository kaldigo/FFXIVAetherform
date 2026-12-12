"""Regression checks for V4 source inputs and contact paths."""
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy import sparse

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/"runtime/refit"), str(root/"tools/zone-analysis")]
from runtime_v4 import load_index_maps
from v4_local_contact import contact_decision
from v4_shared_drape import solve_drape_contacts


class TransferTests(unittest.TestCase):
    def test_driver_sheet_is_not_reattached_to_a_second_carrier(self):
        from v4_attachments import ordinary_bindings
        # Zone 3 belongs to the second lining and also touches the first host.
        # Only its adjacent trim (zone 4) should receive attachment transport.
        triangle = np.array([[0.,0.,0.], [10.,0.,0.], [0.,10.,0.]])
        rest = np.vstack([triangle+[0,0,i] for i in range(5)])
        topo = dict(position=rest, flat=rest.copy(), triangles=np.arange(15).reshape(-1,3),
                    sourceFace=np.arange(5))
        zones = [dict(id=i) for i in range(5)]
        for i in (3,4):
            zones[i]["carrier"] = dict(zone=0)
        groups = [dict(host_zones=[i], follower_zones=[i+1]) for i in (0,2)]
        bound, attached = ordinary_bindings(topo,np.arange(5),dict(zones=zones),groups,{0})
        self.assertEqual(attached, {4:0})
        np.testing.assert_array_equal(bound[0][1][0][0], [12,13,14])

    def test_skin_contact_can_clear_without_a_cloth_crossing(self):
        from unittest.mock import patch
        from v4_local_contact import packed, repair
        # A cloth tip just below the skin, with no cloth-to-cloth contacts.
        rest = np.array([[0.,0.,0.],[10.,0.,0.],[0.,10.,0.],
                         [2.,2.,.12],[5.,2.,.3],[2.,5.,.3]])
        tri = np.arange(6).reshape(-1,3)
        p = rest.copy()
        p[3,2] = -.05
        stock = dict(position=rest,flatPosition=rest.copy(),sourcePosition=rest[tri])
        mesh = dict(position=p,triangles=tri,sourceFace=np.arange(2))
        zones = dict(zones=[dict(id=i,sourceFaces=[i]) for i in range(2)])
        atlas = dict(bodyTriangles=tri[:1],mappedPosition=rest,targetPosition=rest)
        addresses = dict(crossings=np.array([[0,1]]),exterior=np.array([0]),body_centres=0,
                         skin_faces=np.array([True,False]),weld=tri,orientation=np.zeros(2,bool))
        links = (np.arange(6),np.arange(6),np.empty((0,2),int))
        before = dict(exterior_skin=1,exterior_cloth=0,all_crossings=1,open_seams=0,
                      orientation_flags=0,deepest_body_probe_mm=.05)
        after = dict(before,exterior_skin=0,all_crossings=0)
        clear = dict(addresses,exterior=np.empty(0,int))
        with patch("v4_local_contact.audit",return_value=(after,clear)):
            final, report = repair(mesh,stock,{},zones,atlas,before,addresses,links,dict(shared_groups=[]))
        self.assertEqual(report["exterior_skin"],0)
        np.testing.assert_array_equal(packed(final[:3]),packed(p[:3]))
        self.assertGreater(final[3,2],p[3,2])

    def test_native_position_precision(self):
        import struct
        from v4_local_contact import packed
        f32 = lambda x: struct.unpack("<f",struct.pack("<f",x))[0]
        points = np.array([[1031.342451, -148.850437, 0.000834567]])
        expected = [[f32(f32(x)/1000)*1000 for x in points[0]]]
        np.testing.assert_array_equal(packed(points),expected)
        np.testing.assert_array_equal(packed(packed(points)),expected)

    def test_job_local_maps(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path/"index-3.bgra").write_bytes(bytes(range(8)))
            (path/"index-1.bgra").write_bytes(b"short")
            entries = [dict(width=2, height=1, slot=x) for x in (3, 1, 2, -1, "3")]
            cfg = dict(assets=directory, indexMaps=entries + [None, {}])
            maps = load_index_maps(cfg)
            self.assertEqual(list(maps), [3])
            self.assertEqual(maps[3].tolist(), [[[0,1,2,3], [4,5,6,7]]])
            self.assertEqual(load_index_maps({}), {})

    def test_nearby_secondary_includes_both_layers(self):
        triangle = np.array([[0.,0.,0.],[30.,0.,0.],[0.,30.,0.]])
        native = np.array([triangle+[0,0,z] for z in (0,1,9,10,20,21)])
        groups = [dict(host_zones=[i], follower_zones=[i+1]) for i in (0,2,4)]
        result = contact_decision(native, np.arange(6), groups)
        self.assertEqual(result["detected_zones"], [2,3])
        self.assertEqual(result["primary_host_zones"], [0])
        self.assertEqual(contact_decision(native, np.arange(6), [])["detected_zones"], [])

    def test_ordinary_drape_with_body_sample(self):
        body = np.array([[[0.,0.,0.],[40.,0.,0.],[0.,40.,0.]]])
        rest = body[0]+[0,0,2]
        tri = np.array([[0,1,2]])
        rounds = []
        result = solve_drape_contacts(rest, rest.copy(), np.zeros(3,bool), tri, tri, rest,
                                      sparse.csr_matrix([[.4,.3,.3]]), body, rounds)
        np.testing.assert_array_equal(result, rest)
        self.assertEqual(rounds[0]["body_overlap"], 0)


if __name__ == "__main__":
    unittest.main()
