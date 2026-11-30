import contextlib,io,tempfile,unittest
from pathlib import Path
import numpy as np
from fitting_density_proxy import build
from garment_analysis import digest


class DensityProxyTests(unittest.TestCase):
    def test_surface_reduction_keeps_reference_bindings_and_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=np.array([[x,y,0.] for y in range(11) for x in range(-10,11)],float);t=[]
            for y in range(10):
                for x in range(20):
                    i=y*21+x;t.extend([[i,i+1,i+21],[i+1,i+22,i+21]])
            t=np.array(t);uv=p[t][...,:2]/20;weights=np.ones((len(t),3,1));source=root/'af.npz';np.savez_compressed(source,position=p,triangles=t,uv=uv,weights=weights,boneNames=np.array(['body']),group=np.array(['surface']*len(t)))
            before=digest(source)
            with contextlib.redirect_stdout(io.StringIO()):r=build(source,root/'proxy',.5,.5,update=True)
            with np.load(root/'proxy/fitting-density-reference.npz') as data:low={k:data[k] for k in data.files}
            face=low['sourceAFFace'];bary=low['sourceAFBarycentric'];mapped=np.einsum('nc,ncj->nj',bary,p[t[face]])
            self.assertLess(len(low['triangles']),len(t));self.assertTrue(r['sampledShapePassed']);self.assertEqual(digest(source),before)
            np.testing.assert_allclose(mapped,low['position'],atol=1e-8);np.testing.assert_allclose(low['weights'].sum(2),1,atol=1e-12)
            self.assertNotIn('uv',low);self.assertEqual(r['lockedPositionMaximumErrorMm'],0)


if __name__=='__main__':unittest.main()
