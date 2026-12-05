import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'tools/zone-analysis'),str(ROOT/'runtime/refit')]
from zone_final_acceptance import source_orientation,analysis_readiness,contacts

class FinalAcceptance(unittest.TestCase):
    def test_corrected_initial_fold_is_judged_against_rotated_source(self):
        p=np.array([[0.,0,0],[1,0,0],[0,1,0]]);t=np.array([[0,1,2]]);R=np.array([[1.,0,0],[0,0,-1],[0,1,0]])
        mesh=dict(position=p,triangles=t,sourceFace=np.array([0]));binding=dict(bodyRotation=np.tile(R,(3,1,1)));report=dict(zones=[dict(id=0,model='body-relative')]);graph=dict(faceZone=np.array([0]))
        result=source_orientation(mesh,p@R.T,binding,report,graph,R);self.assertEqual(result['opposedFaces'],[])
        result=source_orientation(mesh,(p@R.T)[[0,2,1]],binding,report,graph,R);self.assertEqual(result['opposedFaces'],[0])
        collapsed=p.copy();collapsed[2]*=1e-6;result=source_orientation(mesh,collapsed@R.T,binding,report,graph,R);self.assertEqual(result['collapsedFaces'],[0])

    def test_underobserved_support_requires_an_explicit_proper_frame(self):
        report=dict(zones=[dict(id=0,model='supported-sheet',models=dict(supportOrientationUnderdetermined=True))]);graph=dict(roots={0:np.array([0,1])});solve=dict(assemblyFrame=np.eye(3),allCellsSolved=True)
        result=analysis_readiness(report,graph,solve);self.assertTrue(result['ready']);self.assertEqual(len(result['regularizedSupports']),1)
        solve['assemblyFrame']=np.diag([1,1,-1]);self.assertFalse(analysis_readiness(report,graph,solve)['ready'])
        graph['roots'][0]=np.array([],int);self.assertFalse(analysis_readiness(report,graph,dict(assemblyFrame=np.eye(3),allCellsSolved=True))['ready'])

    def test_only_explicit_native_region_can_defer_a_real_penetration(self):
        p=np.array([[0.,0,0],[2,0,0],[0,2,0],[.5,.5,2],[.5,.5,3],[1,.5,3]]);t=np.array([[0,1,2],[3,4,5]]);q=p.copy();q[3,2]=-1;q[4:,2]=1;mesh=dict(position=p,triangles=t,sourceFace=np.array([4,9]))
        report=contacts(mesh,q,lambda a,b:False);self.assertEqual(len(report['independentPenetrations']),1)
        report=contacts(mesh,q,lambda a,b:False,[(4,9)]);self.assertEqual(report['independentPenetrations'],[]);self.assertEqual(len(report['deferredPenetrations']),1)
        report=contacts(mesh,q,lambda a,b:False,[(4,10)]);self.assertEqual(len(report['independentPenetrations']),1)

if __name__=='__main__':unittest.main()
