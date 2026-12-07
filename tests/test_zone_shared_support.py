"""Counterexamples for common waist fields and support-transition ownership."""
from pathlib import Path
import sys,unittest
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'tools/zone-analysis'),str(root/'runtime/refit'),str(root/'vendor/solver-libraries')]
from zone_shared_support import waist_field,apply


def atlas(wrists=False):
    p=np.array([[x,y,z] for y in (-50,50) for x,z in [(-100,-80),(100,-80),(100,80),(-100,80)]],float)
    t=np.array([[i,(i+1)%4,i+4] for i in range(4)]+[[(i+1)%4,(i+1)%4+4,i+4] for i in range(4)])
    interface=np.array([[p[i]*[1,0,1],p[(i+1)%4]*[1,0,1]] for i in range(4)])
    q=p*[1.1,1,1.2]+[2,3,4]
    if wrists:
        p=np.r_[p,p+[450,0,0]];q=np.r_[q,p[8:]+[80,0,0]];t=np.r_[t,t+8]
    return dict(mappedPosition=p,targetPosition=q,bodyTriangles=t,sourceInterfaceEdges=interface)


def cloth():
    p=np.array([[x,y,100] for y in (25,0,-60) for x in (-50,0,50)]+[[0,0,60],[10,0,60],[0,10,60]],float)
    t=np.array([[0,1,3],[1,4,3],[1,2,4],[2,5,4],[3,4,6],[4,7,6],[4,5,7],[5,8,7],[9,10,11]])
    zones=dict(zones=[dict(id=0,model='body-relative'),dict(id=1,model='supported-sheet'),dict(id=2,model='skin')])
    graph=dict(faceZone=np.array([0]*4+[1]*4+[2]),roots={0:np.arange(3),1:np.arange(3,6),2:np.arange(9,12)})
    binding=dict(uvBackedVertex=np.zeros(len(p),bool),canonicalBodyCutVertex=np.zeros(len(p),bool))
    return dict(position=p,nativeFlatPosition=p,triangles=t),zones,graph,binding


class SharedSupport(unittest.TestCase):
    def test_driver_uses_actual_selected_shape_and_excludes_crossing_wrists(self):
        a=waist_field(atlas());b=waist_field(atlas(True))
        np.testing.assert_allclose(a['scale'],[1.1,1,1.2]);np.testing.assert_allclose(a['translation'],[2,3,4])
        np.testing.assert_allclose(b['scale'],a['scale']);np.testing.assert_allclose(b['translation'],a['translation'])
        body=atlas();body['targetPosition']=body['mappedPosition']*[.9,1,1.3]+[0,0,12]
        c=waist_field(body);np.testing.assert_allclose(c['scale'],[.9,1,1.3]);np.testing.assert_allclose(c['translation'],[0,0,12],atol=1e-12)

    def test_waistband_and_drape_share_one_field_but_skin_is_exact(self):
        mesh,z,g,b=cloth();p=mesh['position'];seed=p+[4,0,-2]
        q,r=apply(mesh,seed,b,z,g,atlas())
        self.assertEqual(r['clothSupportBands'],[0]);np.testing.assert_allclose(q[:9],p[:9]*[1.1,1,1.2]+[2,3,4])
        np.testing.assert_array_equal(q[9:],seed[9:])

    def test_trusted_waistband_attachment_is_not_reclassified_or_moved(self):
        mesh,z,g,b=cloth();b['uvBackedVertex'][0]=True;seed=mesh['position']+[4,0,-2]
        q,r=apply(mesh,seed,b,z,g,atlas());self.assertEqual(r['clothSupportBands'],[])
        np.testing.assert_array_equal(q[:6],seed[:6]);np.testing.assert_array_equal(q[9:],seed[9:])

    def test_no_supported_sheet_or_waist_reference_leaves_the_fit_untouched(self):
        mesh,z,g,b=cloth();seed=mesh['position']+[4,0,-2]
        z['zones'][1]['model']='body-relative';q,r=apply(mesh,seed,b,z,g,atlas())
        self.assertFalse(r['applied']);np.testing.assert_array_equal(q,seed)
        z['zones'][1]['model']='supported-sheet';a=atlas();del a['sourceInterfaceEdges']
        q,r=apply(mesh,seed,b,z,g,a);self.assertFalse(r['applied']);np.testing.assert_array_equal(q,seed)

    def test_partial_morph_uses_the_same_driver_at_the_attempted_fraction(self):
        mesh,z,g,b=cloth();p=mesh['position'];b['bodyMorphFraction']=.25
        q,r=apply(mesh,p,b,z,g,driver=waist_field(atlas()))
        np.testing.assert_allclose(q[:9],p[:9]+.25*(p[:9]*[1.1,1,1.2]+[2,3,4]-p[:9]))
        self.assertEqual(r['bodyMorphFraction'],.25)

    def test_continuation_retains_shared_cloth_driver_at_every_stage(self):
        from unittest.mock import patch
        import zone_continuation as c
        mesh,z,g,b=cloth();p=mesh['position'];initial=p+[10,0,0]
        b['bodyRotation']=np.tile(np.eye(3),(len(p),1,1));g['sharedWaistSupportDriver']=waist_field(atlas());seen=[]
        def prepare(mesh,q,binding,*args,**kwargs):
            fraction=binding['bodyMorphFraction'];seen.append(fraction)
            np.testing.assert_allclose(q[:9],p[:9]+fraction*(p[:9]*[1.1,1,1.2]+[2,3,4]-p[:9]))
            return q,None,None,{}
        def solve(p,t,seed,*args):return seed.copy(),dict(assemblyFrame=np.eye(3),zones=[])
        with patch.object(c,'solve',side_effect=solve),patch.object(c,'prepare_stage',side_effect=prepare),patch.object(c,'clearance',side_effect=lambda mesh,q,*a,**kw:(q,dict(adopted=True,remainingNovelSkinClothPairs=0,remainingClothingPairs=0))),patch.object(c,'source_orientation',return_value=dict(opposedFaces=[],collapsedFaces=[])):
            q,_,audit=c.advance(mesh,initial,b,z,g,None,(None,None,None),None)
        self.assertTrue(audit['accepted']);self.assertEqual(seen,[.25,.5,.75,1.])
        self.assertTrue(all('sharedWaistSupport' in step for step in audit['steps']))

if __name__=='__main__':unittest.main()
