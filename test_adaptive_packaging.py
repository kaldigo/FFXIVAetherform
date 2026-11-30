"""Already-coarse adaptive meshes keep their surface and full corner payload."""
import unittest
from unittest.mock import patch

import numpy as np


class AdaptivePackagingTests(unittest.TestCase):
    def test_already_coarse_surface_is_not_upsampled_and_keeps_lineage(self):
        import garment_simplification as reduction
        import run_garment_pipeline as pipeline
        import benchmark_refit_replacement as benchmark
        import run_adaptive_study as study
        from test_garment_simplification import fixture

        high, mesh, af = fixture()
        af['position'] *= .01
        before = {k: v.copy() for k,v in mesh.items()}
        captured = []
        def evaluate(*args, **kwargs):
            captured.append(reduction.simplify(high,mesh,af,['top'],'unused-test-backend'))
        with patch.object(pipeline,'prepare',pipeline.prepare), patch.object(reduction,'simplify',reduction.simplify), patch.object(benchmark,'new_case',evaluate):
            study.case('unused-test-output','synthetic')
        result, report = captured[0]
        self.assertEqual(len(result['triangles']),len(mesh['triangles']))
        self.assertGreater(report['targetTriangles'],len(mesh['triangles']))
        np.testing.assert_array_equal(result['position'][result['triangles']],mesh['position'][mesh['triangles']])
        for key in ['uv','weights']:
            np.testing.assert_array_equal(result[key],mesh[key])
        # Shared vertices may retain a corner from an adjacent native face.
        # Its barycentric provenance must replay the same surface point.
        native=high['position'][high['triangles']]
        replay=np.einsum('fci,fcij->fcj',result['cornerNativeBarycentric'],native[result['cornerNativeFace']])
        np.testing.assert_allclose(replay,result['position'][result['triangles']],atol=1e-12)
        for key,value in before.items():
            np.testing.assert_array_equal(mesh[key],value)


if __name__=='__main__':
    unittest.main()
