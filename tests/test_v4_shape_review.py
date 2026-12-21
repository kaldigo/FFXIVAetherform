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


if __name__=='__main__':
    unittest.main()
