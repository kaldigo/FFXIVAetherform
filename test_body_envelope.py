import unittest
import numpy as np
from garment_body_envelope import envelope
from garment_geometry import operator
from test_surface_reference import fixture


class BroadBodyEnvelopeTests(unittest.TestCase):
    def test_gear_bulge_does_not_enter_underlying_flat_body(self):
        body,t,_=fixture();gear=body.copy();gear[:,2]=np.exp(-((body[:,0]-8)**2+(body[:,1]-8)**2)/16)
        n=np.tile([0.,0,1.],(len(body),1));out,_=envelope(gear,body,n,t,np.ones(len(t),bool))
        np.testing.assert_allclose(out,body,atol=1e-10)

    def test_body_detail_reduces_without_moving_weighted_centre(self):
        p,t,_=fixture();body=p.copy();body[40,2]=1
        n=np.tile([0.,0,1.],(len(p),1));out,_=envelope(p,body,n,t,np.ones(len(t),bool))
        self.assertLess(out[:,2].std(),body[:,2].std())
        _,mass=operator(p,t)
        np.testing.assert_allclose(np.average(out,axis=0,weights=mass),np.average(body,axis=0,weights=mass),atol=1e-10)


if __name__=='__main__':unittest.main()
