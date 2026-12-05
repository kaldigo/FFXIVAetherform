import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'runtime/refit'),str(ROOT/'tools/zone-analysis')]
import numpy as np
from mesh_crossings import crossing_pairs
from mesh_crossings_cache import CrossingCache


class CrossingCacheTests(unittest.TestCase):
    def test_oversized_margin_is_reduced_before_disabling_reuse(self):
        a=np.array([[[0.,0,0],[1,0,0],[0,1,0]]]);b=a+[0,0,.4]
        cache=CrossingCache(max_candidates=0)
        np.testing.assert_array_equal(cache.query(a,b),crossing_pairs(a,b))
        self.assertFalse(cache.disabled);self.assertLess(cache.padding,.4)
        np.testing.assert_array_equal(cache.query(a,a),crossing_pairs(a,a))
        self.assertTrue(cache.disabled) # intrinsic contact exceeds this budget

    def test_two_moving_domains_match_complete_search(self):
        rng=np.random.default_rng(601);a=rng.normal(size=(30,3,3));b=rng.normal(size=(40,3,3));cache=CrossingCache()
        for step in range(10):
            a+=rng.normal(scale=.01 if step%3 else 2.,size=a.shape);b+=rng.normal(scale=.02,size=b.shape)
            np.testing.assert_array_equal(cache.query(a,b),crossing_pairs(a,b))
        self.assertGreater(cache.rebuilds,1)

    def test_shared_vertex_exclusion_and_changed_topology(self):
        rng=np.random.default_rng(608);p=rng.normal(size=(30,3));t=np.arange(30).reshape(-1,3);t[1,0]=t[0,0];cache=CrossingCache()
        np.testing.assert_array_equal(cache.query(p[t],p[t],t),crossing_pairs(p[t],p[t],t))
        t=t[::-1].copy();np.testing.assert_array_equal(cache.query(p[t],p[t],t),crossing_pairs(p[t],p[t],t))
        self.assertEqual(cache.rebuilds,2)

    def test_large_motion_cannot_hide_new_contact(self):
        a=np.array([[[0.,0,0],[1,0,0],[0,1,0]]]);b=a+[10,0,0];cache=CrossingCache()
        self.assertEqual(len(cache.query(a,b)),0)
        b-=10.;b[:,:,1:]+=10.
        np.testing.assert_array_equal(cache.query(a,b),crossing_pairs(a,b));self.assertEqual(cache.rebuilds,2)
        self.assertEqual(len(cache.query(a,b)),1)

    def test_diagonal_motion_uses_euclidean_bound(self):
        a=np.array([[[0.,0,0],[1e-5,0,0],[0,1e-5,0]]]);b=a+8e-4;cache=CrossingCache()
        self.assertEqual(len(cache.query(a,b)),0)
        self.assertEqual(len(cache.query(a,a)),1)
        self.assertEqual(cache.rebuilds,2)

    def test_cache_memory_limit_preserves_exact_check(self):
        a=np.array([[[0.,0,0],[1,0,0],[0,1,0]]]);cache=CrossingCache(max_candidates=0)
        np.testing.assert_array_equal(cache.query(a,a),crossing_pairs(a,a));self.assertTrue(cache.disabled)
        np.testing.assert_array_equal(cache.query(a,a),crossing_pairs(a,a))

    def test_empty_domain_and_tolerance_change(self):
        a=np.array([[[0.,0,0],[1,0,0],[0,1,0]]]);cache=CrossingCache()
        self.assertEqual(cache.query(a[:0],a).shape,(0,2))
        cache.query(a,a);cache.query(a,a,tolerance=1e-7);self.assertEqual(cache.rebuilds,2)

    def test_contact_source_caches_update_current_frames(self):
        from zone_adaptive_contacts import source_contact_rows,contact_rows,axes,axes_many
        p=np.array([[0.,0,0],[1,0,0],[0,1,0],[0.,0,1],[1,0,1],[0,1,1],[0.,0,2],[1,0,2],[0,1,2]])
        t=np.arange(9).reshape(-1,3);pairs=np.array([[1,0],[2,0]]);skin=np.array([True,False,False]);fixed=np.repeat(skin,3)
        np.testing.assert_array_equal(axes_many(p[t[pairs]]),np.array([axes(v) for v in p[t[pairs]]]))
        random=np.random.default_rng(661).normal(size=(40,2,3,3))
        np.testing.assert_array_equal(axes_many(random),np.array([axes(v) for v in random]))
        source_cache={};adaptive_cache={}
        for step in range(3):
            q=p.copy();q[:3,2]+=.1*step;q[1,2]+=.01*step
            old=source_contact_rows(p,q,t,pairs,skin);new=source_contact_rows(p,q,t,pairs,skin,cache=source_cache)
            np.testing.assert_array_equal(old[0].toarray(),new[0].toarray());np.testing.assert_array_equal(old[1],new[1])
            old=contact_rows(p,q,t,pairs,skin,fixed);new=contact_rows(p,q,t,pairs,skin,fixed,cache=adaptive_cache)
            np.testing.assert_array_equal(old[0].toarray(),new[0].toarray());np.testing.assert_array_equal(old[1],new[1])


if __name__=='__main__':unittest.main()
