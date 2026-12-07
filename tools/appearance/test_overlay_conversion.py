import unittest
import numpy as np
from expand_catalogue import separate,pair_layers,colour_model,region_weights

class ConversionTests(unittest.TestCase):
    def test_skin_is_removed_and_two_ink_regions_recompose(self):
        clean=np.full((4,6,4),255,np.uint8);clean[:,:,:3]=[225,201,189]
        ink=np.zeros((4,6,3),np.float32);ink[:,:3]=[.8,.1,.2];ink[:,3:]=[.1,.2,.8]
        alpha=np.zeros((4,6),np.float32);alpha[1:3,:]=.7
        painted=clean.copy();painted[:,:,:3]=np.uint8((clean[:,:,:3]/255*(1-alpha[:,:,None])+ink*alpha[:,:,None])*255+.5)
        art=separate(painted,clean)
        self.assertTrue(np.all(art[0,:,3]==0),'Unmarked skin leaked into the overlay')
        a=art[:,:,3:4]/255
        recomposed=clean[:,:,:3]*(1-a)+art[:,:,:3]*a
        self.assertLessEqual(np.max(np.abs(recomposed-painted[:,:,:3])),2)
    def test_black_white_pair_recovers_shared_skin_and_alpha(self):
        clean=np.full((4,4,3),.72,np.float32);alpha=np.full((4,4),.4,np.float32)
        black=np.uint8(np.dstack((clean*(1-alpha[:,:,None]),np.ones((4,4))))*255)
        white=np.uint8(np.dstack((clean*(1-alpha[:,:,None])+alpha[:,:,None],np.ones((4,4))))*255)
        actual,recovered=pair_layers(black,white)
        self.assertTrue(np.allclose(actual,alpha,atol=2/255));self.assertTrue(np.allclose(recovered,clean,atol=3/255))
    def test_multiple_inks_stay_separate_for_custom(self):
        art=np.zeros((16,16,4),np.uint8);art[:,:8]=[230,20,40,255];art[:,8:]=[20,50,235,255]
        centers=colour_model(art);self.assertEqual(len(centers),2)
        weights=region_weights(art,centers)
        self.assertTrue(np.all(weights.sum(axis=2)==255))
        self.assertNotEqual(int(np.argmax(weights[4,4])),int(np.argmax(weights[4,12])))
        art[0,0,3]=0;self.assertTrue(np.all(region_weights(art,centers)[0,0]==0))

if __name__=='__main__':unittest.main()
