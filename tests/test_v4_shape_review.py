from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import v4_shape_review as shapes


class ShapeReviewTests(unittest.TestCase):
    def setUp(self):
        self.h = shapes.HEIGHT[:,None]
        self.layer = np.zeros((len(self.h),len(shapes.ANGLE)),int)
        self.source = 200.-.04*(self.h-850.)+self.layer

    def measure(self, change, hanging=True, origin=None):
        source = self.source if origin is None else origin
        grid = np.stack([source,source+change,self.h+self.layer,self.layer*0.],axis=2)
        return shapes.measure(grid,self.layer,{0},hanging)

    def test_authored_pleat_and_translation(self):
        source = self.source+20*np.cos(self.h/12.)
        self.assertFalse(shapes.review(self.measure(15.,origin=source)))

    def test_drape_and_waist(self):
        peak = 24*np.exp(-.5*((self.h-920.)/40.)**2)
        result=self.measure(peak)
        self.assertIn('seatBulge',shapes.review(result))
        self.assertLessEqual(abs(result['seatBulge']['sourceY']-920),5)
        self.assertNotIn('seatBulge',self.measure(peak,False))
        tuck = 30*np.clip((self.h-800.)/100.,0.,1.)
        self.assertIn('pullback',shapes.review(self.measure(tuck)))
        self.assertNotIn('pullback',self.measure(tuck,False))

    def test_ripples_and_separate_panels(self):
        self.assertIn('wave',shapes.review(self.measure(8*np.cos(self.h*np.pi/40.))))
        self.layer[self.h.ravel()>=900]=1
        self.assertFalse(shapes.review(self.measure(45.*self.layer)))

    def test_ray_carries_source_address(self):
        source=np.array([[[-20.,800.,-100.],[20.,800.,-100.],[0.,900.,-100.]]])
        grid,layer=shapes.profiles(source,source+[0.,5.,-15.],np.array([4]))
        i=np.where(shapes.HEIGHT==850)[0][0]
        j=np.where(shapes.ANGLE==0)[0][0]
        np.testing.assert_allclose(grid[i,j],[100.,115.,855.,0.])
        self.assertEqual(layer[i,j],4)
        self.assertEqual(layer[i,0],-1)


    def profile(self, key, cloth, gaps):
        heights = np.arange(len(cloth))*5
        trace = [[int(y),float(a),float(b)] for y,(a,b) in zip(heights,gaps)]
        return {key: dict(mm=30., span=int(heights[-1]), vanillaReturn=4.,
                          actualReturn=12., profile=[[int(y),float(a),float(b)] for y,(a,b) in zip(heights,cloth)],
                          envelope=dict(trace=trace, old_max=max(a for a,b in gaps),
                                        new_max=max(b for a,b in gaps), minRise=5.,
                                        gap_change=max(abs(a-b) for a,b in gaps), coverage=True))}

    def test_body_expansion_does_not_mask_a_new_fold(self):
        cloth = [(100.,100.+x) for x in (0,10,25,10,0)]
        row = self.profile("bulge",cloth,[(5.,6.)]*5)
        self.assertEqual(shapes.body_context(row,"bulge"),"body following")
        self.assertEqual(shapes.priorities(row),[])
        row["bulge"]["envelope"]["minRise"] = -1.
        self.assertEqual(shapes.priorities(row),["bulge"])
        row = self.profile("bulge",cloth,[(5.,5.+x) for x in (0,10,25,10,0)])
        self.assertEqual(shapes.priorities(row),["bulge"])

    def test_clearance_offset_and_new_turn(self):
        cloth=[(v,v+12.) for v in (100.,110.,120.,118.,116.)]
        row=self.profile("pullback",cloth,[(v-80.,v-72.) for v,_ in cloth])
        self.assertEqual(shapes.body_context(row,"pullback"),"existing bend")
        row["pullback"]["vanillaReturn"]=-2.
        self.assertEqual(shapes.priorities(row),["pullback"])
        row["pullback"].pop("envelope")
        self.assertEqual(shapes.priorities(row),["pullback"])

    def test_relative_loss_at_hem_and_triangle_distance(self):
        row=self.profile("seatBulge",[(150.,175.)]*17,[(30.,10.)]*4+[(30.,30.)]*13)
        self.assertEqual(shapes.body_context(row,"seatBulge"),"lower panel losing clearance")
        gap=shapes.query(np.array([[[0.,0,0],[1,0,0],[0,1,0]]]))
        np.testing.assert_allclose(gap(np.array([[.2,.1,3.],[1.,1.,0.],[-2.,0.,0.]])),[3.,.5**.5,2.])


    def test_reversal_independent_of_larger_existing_tuck(self):
        # A deepened existing tuck on one side must not hide a different,
        # newly inverted flare just below the old 4 mm threshold.
        t = np.clip((self.h-840.)/40.,0.,1.)
        right = shapes.ANGLE[None,:] > 0
        src = 160.-4.*t+np.where(right,15.*t,0.)
        row = self.measure(np.where(right,18.*t,7.*t),origin=src)
        self.assertIn('reversal',shapes.priorities(row))
        self.assertLess(row['reversal']['angle'],0)
        self.assertLess(row['reversal']['mm'],4.)
        self.assertGreater(row['pullback']['mm'],4.)

    def test_mixed_source_bend_stays_visible_separately(self):
        # A pleat oscillating every 10 mm never has a continuously
        # flared 40 mm interval, but its net flare must still be tested.
        t = np.clip((self.h-840.)/40.,0.,1.)
        flat = self.source-4.*t
        smooth = self.measure(12.*t,origin=flat)
        self.assertIn('continuousReversal',shapes.review(smooth))
        folded = self.measure(12.*t,origin=flat+np.cos(self.h*np.pi/5.))
        self.assertIn('reversal',shapes.review(folded))
        self.assertNotIn('continuousReversal',shapes.review(folded))

    def test_release_retains_known_issues_and_requires_coverage(self):
        case = dict(model='known', status='measured', hanging=True,
                    reversal=dict(mm=3.,hostConfirmed=True))
        r = shapes.release_review([case],{'known':'prior','missing':'missing'})
        self.assertIn('known',r['unresolved'])
        self.assertEqual(r['missing'],{'missing':'missing'})
        case.pop('reversal')
        self.assertFalse(any(shapes.release_review([case],{'known':'prior'}).values()))
        case['hanging'] = False
        self.assertIn('known',shapes.release_review([case],{'known':'prior'})['missing'])


    def test_saved_model_uses_world_heights_and_both_sides(self):
        def plane(top, bottom):
            pts=np.array([[-200.,910.,-top],[200.,910.,-top],
                          [-200.,870.,-bottom],[200.,870.,-bottom]])
            return pts[[[0,1,2],[1,3,2]]]
        source, fitted = plane(130.,140.), plane(150.,144.)
        angles = [-33,33]
        rows = shapes.saved_turns(source,fitted,910,40,angles)
        self.assertEqual([w['angle'] for w in rows],angles)
        self.assertTrue(all(w['vanilla'] < -10 and w['saved'] > 6 for w in rows))
        case = dict(model='c0201e0165_dwn--v1',status='measured',hanging=True)
        self.assertTrue(shapes.release_review([case],{})['unresolved'])
        case['savedTurns'] = rows
        self.assertTrue(shapes.release_review([case],{})['unresolved'])
        case['savedTurns'] = shapes.saved_turns(source,source,910,40,angles)
        self.assertFalse(shapes.release_review([case],{})['unresolved'])
        with self.assertRaises(ValueError):
            shapes.saved_turns(source,fitted+[0.,5.,0.],910,40,angles)


if __name__=='__main__':
    unittest.main()
