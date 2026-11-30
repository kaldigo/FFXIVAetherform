"""Free-rim identification must distinguish silhouettes from joins and skin."""
import unittest,json
from pathlib import Path
import numpy as np
from garment_analysis import incidence,chains
from garment_free_rims import detect_free_rims
from garment_topology import weld_garment


class FreeRimTests(unittest.TestCase):
    def fixture(self):
        angle=np.linspace(-.7,.7,7);p=np.c_[np.sin(angle),np.cos(angle),np.zeros(7)];v=np.r_[p,[[0,0,0]]];t=np.array([[7,i,i+1] for i in range(6)]);return np.r_[v,v],np.r_[t,t[:,::-1]+len(v)]

    def detect(self,v,t,role='cloth',blocked=()):
        return detect_free_rims(v,t,np.zeros(len(t),int),{'0':dict(role=role)},incidence(t),chains,blocked_vertices=blocked)

    def test_paired_rim_is_once_and_corners_stay_endpoints(self):
        v,t=self.fixture();c,r=self.detect(v,t);self.assertEqual(len(c),1);self.assertEqual(c[0]['nativeVertices'],list(range(7)))
        self.assertEqual(len(c[0]['nativeVertices']),len(set(c[0]['nativeVertices'])))

    def test_single_sheet_and_skin_are_not_inferred_free(self):
        v,t=self.fixture()
        for tri,role in [(t[:6],'cloth'),(t,'skin'),(t,'unknown')]:
            c,r=self.detect(v,tri,role);self.assertEqual(c,[]);self.assertTrue(r['deferredBoundaries'])

    def test_explicit_attachment_splits_the_outline(self):
        v,t=self.fixture();c,r=self.detect(v,t,blocked=[3]);self.assertTrue(c)
        self.assertTrue(all(3 not in x['nativeVertices'] for x in c));self.assertTrue(any(x['reason']=='explicit attachment or support' for x in r['deferredBoundaries']))

    def test_repeated_detection_is_deterministic(self):
        v,t=self.fixture();self.assertEqual(self.detect(v,t),self.detect(v,t))

    def test_paired_outline_near_skin_is_kept_as_a_contact_boundary(self):
        v,t=self.fixture();offset=len(v);v=np.r_[v,[[-5,-5,-2],[5,-5,-2],[0,5,-2]]];t=np.r_[t,[[offset,offset+1,offset+2]]];material=np.r_[np.zeros(len(t)-1,int),1]
        c,r=detect_free_rims(v,t,material,{'0':dict(role='cloth'),'1':dict(role='skin')},incidence(t),chains)
        self.assertEqual(c,[]);self.assertTrue(any(x['reason']=='source skin contact neighborhood' for x in r['deferredBoundaries']))

    def test_single_sheet_and_crease_domains_are_eligible_only_in_contact_mode(self):
        v,t=self.fixture()
        for cloth in [t[:6],t]:
            offset=len(v);vv=np.r_[v,[[-5,-5,-2],[5,-5,-2],[0,5,-2]]]
            tt=np.r_[cloth,[[offset,offset+1,offset+2]]];material=np.r_[np.zeros(len(cloth),int),1]
            curves,report=detect_free_rims(vv,tt,material,{'0':dict(role='cloth'),'1':dict(role='skin')},incidence(tt),chains,contact_only=True)
            self.assertTrue(curves)
            self.assertTrue(all(x['kind']=='contact_silhouette' for x in curves))
            self.assertGreater(report['eligiblePhysicalEdges'],0)

    @unittest.skipUnless(Path('outputs/nine-outfit-current-v1/c0201e6063_top/run/analysis.json').exists(),'Local Scorpion source unavailable')
    def test_scorpion_upper_rim_found_without_an_outfit_selector(self):
        base=Path('outputs/nine-outfit-current-v1/c0201e6063_top/run');s=np.load(base/'prepared/source-reference.npz');a=json.loads((base/'analysis.json').read_text());v,t=weld_garment(s)
        c,r=detect_free_rims(v,t,s['sourceMaterial'],a['materialRoles'],incidence(t),chains)
        from trace_scorpion_rim import ARC
        self.assertTrue(any(x['nativeVertices']==ARC.tolist() or x['nativeVertices']==ARC[::-1].tolist() for x in c))


if __name__=='__main__':unittest.main()
