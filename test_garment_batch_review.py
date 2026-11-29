"""Diagnostic shape previews must not become accepted fits or change guards."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import garment_pipeline as stages
import review_garment_batch as batch


class BatchReviewTests(unittest.TestCase):
    def test_intersecting_shape_can_be_seen_but_is_never_accepted(self):
        p=np.array([[-1.,-1,0],[1,-1,0],[0,1,0],[0,-.5,-1],[0,-.5,1],[0,.5,0]])
        t=np.array([[0,1,2],[3,4,5]])
        result,history=batch.proposed_correction(p,t,np.zeros_like(p),check_intersections=True)
        np.testing.assert_array_equal(result,p);self.assertGreater(history[0]['intersections'],0);self.assertTrue(history[0]['shapePreviewOnly']);self.assertFalse(history[0]['geometryAccepted'])

    def test_preview_limits_movement_and_keeps_zero_corrections_exact(self):
        p=np.array([[0.,0,0],[10,0,0],[0,10,0]]);t=np.array([[0,1,2]]);c=np.array([[0.,0,0],[0,0,0],[0,0,5.]])
        q,history=batch.proposed_correction(p,t,c,max_move=2.)
        np.testing.assert_array_equal(q[:2],p[:2]);self.assertAlmostEqual(np.linalg.norm(q-p,axis=1).max(),2.)

    def test_preview_marks_deferred_intersection_checks_explicitly(self):
        p=np.array([[0.,0,0],[10,0,0],[0,10,0]]);_,history=batch.proposed_correction(p,np.array([[0,1,2]]),np.zeros_like(p))
        self.assertIsNone(history[0]['intersections']);self.assertTrue(history[0]['intersectionAuditDeferred']);self.assertFalse(history[0]['geometryAccepted'])

    def test_tight_raster_bounds_preserve_image_and_visible_faces(self):
        from surface_diagnostics import raster
        rng=np.random.default_rng(24);tri=rng.uniform(-1,1,(300,3,3))
        a,af,ab=raster(tri,'front',(-1.2,1.2,-1.2,1.2),(55,55));b,bf,bb=raster(tri,'front',(-1.2,1.2,-1.2,1.2),(55,55),tight_bounds=True)
        np.testing.assert_array_equal(np.array(a),np.array(b));np.testing.assert_array_equal(af,bf);np.testing.assert_array_equal(ab,bb)

    def test_failed_preview_restores_production_geometry_guard(self):
        original=stages.safe_correction
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);folder=root/'case';folder.mkdir();config=root/'config.json';config.write_text(json.dumps(dict(output=str(root/'run'))));manifest=root/'cases.json';manifest.write_text(json.dumps(dict(cases=[dict(folder=str(folder),config=str(config),model='synthetic',name='Synthetic')])) )
            with patch.object(batch.pipeline,'run',side_effect=ValueError('intentional test failure')),patch.object(batch,'gallery'):
                rows=batch.run_batch(manifest)
            self.assertEqual(rows[0]['status'],'failed-stage');self.assertIs(stages.safe_correction,original)

if __name__=='__main__':unittest.main()
