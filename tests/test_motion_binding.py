import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runtime/shapes'))
import motion_bind as mb
from types import SimpleNamespace

class MotionBindingTests(unittest.TestCase):
    def test_four_and_eight_influence_streams(self):
        import json,hashlib,tempfile
        with tempfile.TemporaryDirectory() as folder:
            f=Path(folder)
            for typ,n in [(8,4),(17,8)]:
                raw=bytes(12)+bytes([255])+bytes(n-1)+bytes(n)+bytes(6)
                (f/'file').write_bytes(raw)
                fields=[dict(usage=k,usageIndex=0,offset=o,stride=12+2*n,type=t)
                        for k,o,t in [(0,0,2),(1,12,typ),(2,12+n,typ)]]
                mesh=dict(vertexCount=1,indexCount=3,indexOffset=12+2*n,
                          fields=fields,palette=['root'],id=0,material='b0001')
                data=dict(sourcePath=str(f/'file'),sha256=hashlib.sha256(raw).hexdigest(),
                          levels=[dict(meshes=[mesh])])
                (f/'meta').write_text(json.dumps(data))
                m=next(mb.meshes(f/'meta'))
                self.assertEqual(m.w.shape,(1,n))
                self.assertTrue(m.skin)
                self.assertEqual(m.w.sum(),1)

    def test_far_weights_and_split_copies(self):
        from unittest.mock import patch
        x=np.array([[0.,0,0],[1,0,0],[0,1,0]])
        skin=SimpleNamespace(x=x,t=np.array([[0,1,2]]),palette=['root','j_ude_a_l'],
                             idx=np.array([[0,1]]*3),w=np.array([[0.,1.]]*3))
        garment=SimpleNamespace(x=x[[1,1,2]]*100,palette=skin.palette,idx=skin.idx,
                                w=np.array([[.8,.2]]*3))
        def sample(*args):
            return np.array([1.,1.,30.]),np.zeros(3,int),np.tile([1.,0.,0.],(3,1))
        with patch.object(mb,'N',skin.palette,create=True),patch.object(mb,'P',[-1,0],create=True):
            m=mb.recalibrate(garment,skin,np.zeros((2,4,4)),sample,lambda q:q)
        self.assertTrue(np.allclose(m.w[2],garment.w[2]))
        self.assertTrue(np.array_equal(m.w[0],m.w[1]))
        self.assertGreater(m.w[0,1],garment.w[0,1])
        self.assertTrue(np.all(np.rint(m.w*255).sum(1)==255))
