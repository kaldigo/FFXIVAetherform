"""Coarse skin sampling does not create hard interior reconstruction pins."""
import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'runtime/refit'))
from garment_analysis import analyze

class SkinControls(unittest.TestCase):
    def test_smooth_skin_interior_releases_while_real_boundary_stays_fixed(self):
        p=np.array([[0.,0,0],[10,0,0],[10,10,0],[0,10,0],[5,5,1.]])
        t=np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]]);source=dict(sourcePosition=p[t],sourceNormal=np.tile([0.,0,1],(4,3,1)),sourceUv=np.zeros((4,3,2)),sourceMaterial=np.zeros(4,int))
        control=dict(position=p,triangles=t,sourceFace=np.arange(4),sourceBarycentric=np.repeat(np.eye(3)[None],4,0))
        report=analyze(source,control,[dict(material=dict(ShaderPackage=dict(Name='skin.shpk')))])
        self.assertNotIn(4,report['reconstructionProtectedVertices'])
        self.assertTrue(set(range(4))<=set(report['reconstructionProtectedVertices']))
        self.assertEqual(report['reconstructionControlPolicy'],'analysis-surface-interiors-v3')

if __name__=='__main__':unittest.main()
