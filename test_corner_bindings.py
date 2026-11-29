"""Regression checks for retaining exact available corner correspondence."""
import json,unittest
import numpy as np
import restore_native_corner_bindings as r
from refine_hybrid_uv_map import centre_trace

@unittest.skipUnless((r.OUT/'mapping.npz').exists(),'Local native corner candidate absent')
class CornerBindingTests(unittest.TestCase):
    def test_all_consistent_corner_bindings_are_hard_constraints(self):
        m=np.load(r.OUT/'mapping.npz');a=np.load(r.AUDIT);prior=np.load(r.SOURCE)
        locked=m['lockedNativeCornerVertex'];p=m['mappedPosition'];t=m['triangles']
        np.testing.assert_array_equal(t,prior['triangles'])
        np.testing.assert_array_equal(p[locked],a['proposedPosition'][locked])
        usable=a['cornerHasNativeReference']&locked[t]
        error=np.linalg.norm(p[t]-a['cornerTargetPosition'],axis=2)
        self.assertLessEqual(float(error[usable].max()),1e-4)
        # In particular, restore bindings that V2 had loosened while fitting
        # triangle centres. This is the actual regression being prevented.
        loosened=locked&(np.linalg.norm(prior['mappedPosition']-a['proposedPosition'],axis=1)>1e-4)
        self.assertGreater(int(loosened.sum()),0)
        np.testing.assert_array_equal(p[loosened],a['proposedPosition'][loosened])

    def test_native_surface_addresses_and_centreline_still_replay(self):
        m=np.load(r.OUT/'mapping.npz');vf=np.load(r.h.VF);prior=np.load(r.SOURCE)
        p=m['mappedPosition'];t=m['triangles']
        replay=np.einsum('ni,nij->nj',m['vanillaBary'],vf['position'][vf['triangles'][m['vanillaFace']]])
        np.testing.assert_allclose(replay,p,atol=1e-8,rtol=0)
        _,trace,_,_=centre_trace(m['afPosition'],t,p,prior['mode'])
        np.testing.assert_allclose(trace[:,0],0,atol=1e-9)
        report=json.loads((r.OUT/'report.json').read_text())
        self.assertEqual(report['orientationScreenFlagCount'],0)

if __name__=='__main__':unittest.main()
