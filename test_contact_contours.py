"""Contact outlines must round with density and remain coupled after a refit."""
import unittest
import numpy as np
from reference_surface import patches,evaluate,unit
from normal_tessellation import refine
from garment_topology import weld_garment
from garment_contact_contours import detect,reconstruct,conform,controls


def fixture():
    count=8;vertices=[];tri=[];norm=[];material=[]
    for side,levels in [(0,[0.,20.,40.]),(1,[0.,-20.,-40.])]:
        offset=len(vertices)
        for y in levels:
            for theta in np.arange(count)*2*np.pi/count:
                vertices.append([50*np.cos(theta)+(.002 if side==0 else 0),y,50*np.sin(theta)])
        for ring in range(2):
            for j in range(count):
                a=offset+ring*count+j;b=offset+ring*count+(j+1)%count
                faces=[[a,a+count,b],[b,a+count,b+count]] if side==0 else [[a,b,a+count],[b,b+count,a+count]]
                tri.extend(faces);material.extend([side]*2)
    vertices=np.array(vertices);tri=np.array(tri);p=vertices[tri]
    n=p.copy();n[:,:,1]=0;n=unit(n)
    source=dict(sourcePosition=p,sourceNormal=n,sourceMaterial=np.array(material))
    v,t=weld_garment(source);rv,rt,parent,bc=refine(v,t,9.)
    mesh=dict(position=rv,triangles=rt,sourceFace=parent,sourceBarycentric=bc)
    analysis=dict(skinFace=np.flatnonzero(np.array(material)[parent]==0).tolist(),
                  materialRoles={'0':{'role':'skin'},'1':{'role':'cloth'}})
    return source,mesh,analysis,v,t


class ContactContourTests(unittest.TestCase):
    def test_refit_does_not_redraw_an_already_fitted_primary_clothing_edge(self):
        source,mesh,analysis,v,t=fixture();policy=detect(source,mesh,analysis)
        s=dict(source,**mesh);p=mesh['position'].copy();s['position']=p
        q=p.copy();pair=policy['pairs'][0];ci=np.array(pair['clothVertex']);u=np.array(pair['clothParameter'])
        q[ci,1]+=.4*np.sin(np.pi*u)
        q[np.unique(mesh['triangles'][analysis['skinFace']]),1]+=.5
        before=q.copy();R=np.tile(np.eye(3),(len(q),1,1))
        result,_,_,_=conform(s,q,R,policy)
        np.testing.assert_array_equal(result[ci],before[ci])
        np.testing.assert_array_equal(q,before)

    def test_density_samples_follow_a_periodic_source_curve_and_native_anchors_stay_exact(self):
        source,mesh,a,v,t=fixture();policy=detect(source,mesh,a)
        self.assertEqual(len(policy['pairs']),8);self.assertEqual(len(policy['curves']),1)
        self.assertTrue(policy['curves'][0]['closed']);self.assertEqual(policy['deferredPairs'],[])
        class Field:
            def sample(self,f,b):return unit(np.einsum('ni,nij->nj',b,source['sourceNormal'][f]))
        old,_=patches(source['sourcePosition'],source['sourceNormal'],t)
        new,report=reconstruct(source,v,t,old,Field(),policy)
        pp=evaluate(new,np.repeat(mesh['sourceFace'],3),mesh['sourceBarycentric'].reshape(-1,3))
        _,first=np.unique(mesh['triangles'].ravel(),return_index=True);p=pp[first]
        np.testing.assert_allclose(p[policy['nativeVertex']],v,atol=1e-10)
        pair=policy['pairs'][0];ids=np.array(pair['clothVertex']);u=np.array(pair['clothParameter']);middle=ids[(u>.01)&(u<.99)]
        radius=np.linalg.norm(p[middle][:,[0,2]],axis=1)
        self.assertGreater(radius.min(),49.)
        self.assertGreater(np.max(np.linalg.norm(p[ids]-mesh['position'][ids],axis=1)),1.)

    def test_skin_follows_garment_with_local_transition_and_preserved_primary_anchors(self):
        source,mesh,a,v,t=fixture();policy=detect(source,mesh,a)
        class Field:
            def sample(self,f,b):return unit(np.einsum('ni,nij->nj',b,source['sourceNormal'][f]))
        old,_=patches(source['sourcePosition'],source['sourceNormal'],t);new,_=reconstruct(source,v,t,old,Field(),policy)
        pp=evaluate(new,np.repeat(mesh['sourceFace'],3),mesh['sourceBarycentric'].reshape(-1,3))
        _,first=np.unique(mesh['triangles'].ravel(),return_index=True);p=pp[first]
        s=dict(source,**mesh);s['position']=p
        skin=np.unique(mesh['triangles'][a['skinFace']]);q=p.copy();radial=q[skin].copy();radial[:,1]=0;radial=unit(radial);q[skin]+=2*radial
        before=q.copy();source_before=p.copy();R=np.tile(np.eye(3),(len(p),1,1))
        result,fixed,changed,report=conform(s,q,R,policy)
        np.testing.assert_array_equal(q,before);np.testing.assert_array_equal(p,source_before)
        for pair in policy['pairs']:
            si=np.array(pair['skinVertex']);ci=np.array(pair['clothVertex']);su=pair['skinParameter'];cu=pair['clothParameter']
            target=np.stack([np.interp(su,cu,result[ci,k]) for k in range(3)],axis=1)
            self.assertLess(np.linalg.norm(result[si]-target,axis=1).max(),.01)
        masters=np.array(policy['nativeVertex'])[policy['curves'][0]['masterNative']]
        np.testing.assert_array_equal(result[masters],before[masters])
        far=skin[p[skin,1]>report['transitionWidthMm']+1]
        np.testing.assert_array_equal(result[far],before[far])
        self.assertGreater(changed.sum(),0);self.assertLess(report['maximumBoundaryErrorMm'],1e-9)

    def test_explicit_corners_remain_corners(self):
        p=np.array([[0.,0,0],[2,0,0],[2,2,0],[0,2,0]])
        ns=[[[0.,0,1.]]]*4;a,b=controls(p,ns,True,[True]*4)
        np.testing.assert_allclose(a,(2*p+np.roll(p,-1,axis=0))/3)
        np.testing.assert_allclose(b,(p+2*np.roll(p,-1,axis=0))/3)

    def test_additional_rim_does_not_overwrite_paired_contact_controls(self):
        from reconstruction_boundary_curves import apply_boundary_curves
        source,mesh,analysis,v,t=fixture();policy=detect(source,mesh,analysis)
        class Field:
            def sample(self,f,b):return unit(np.einsum('ni,nij->nj',b,source['sourceNormal'][f]))
        old,_=patches(source['sourcePosition'],source['sourceNormal'],t)
        new,_=reconstruct(source,v,t,old,Field(),policy)
        for rim in policy['rimCurves']:
            reapplied,_=apply_boundary_curves(source,v,t,new,Field(),[rim])
            for face,a,b in rim['skipFaceEdges']:
                for aa,bb in [(a,b),(b,a)]:
                    key=tuple(2 if k==aa else 1 if k==bb else 0 for k in range(3))
                    np.testing.assert_array_equal(reapplied[key][face],new[key][face])

    def test_thin_return_profile_receives_the_same_bend_without_moving_anchors(self):
        from garment_contact_contours import coherent_profiles
        v=np.array([[0.,0,0],[20,0,0],[0,-1,0],[20,-1,0],[0,10,0],[0,-10,0]])
        t=np.array([[0,1,4],[2,5,3]])
        s=dict(sourcePosition=v[t],sourceNormal=np.tile([0.,0,1.],(2,3,1)),sourceMaterial=np.zeros(2,int))
        pn,_=patches(s['sourcePosition'],s['sourceNormal'],t)
        pn[2,1,0][0,2]=2.;pn[1,2,0][0,2]=2.
        policy=dict(pairs=[dict(clothEdge=[0,1],clothFace=0)],sourceToleranceMm=.01)
        result,report=coherent_profiles(s,v,t,pn,policy)
        self.assertGreater(report['edges'],0)
        self.assertEqual(result[2,0,1][1,2],2.)
        self.assertEqual(result[1,0,2][1,2],2.)
        for key in [(3,0,0),(0,3,0),(0,0,3)]:np.testing.assert_array_equal(result[key],pn[key])

    def test_contact_contour_does_not_exempt_clearance_to_a_different_layer(self):
        from garment_contact_contours import filter_witnesses
        t=np.array([[0,1,2],[3,4,5]])
        w=dict(skinFace=np.array([0,0]),clothFace=np.array([1,1]),skinBary=np.array([[1.,0,0]]*2),clothBary=np.array([[1.,0,0]]*2),sourceGapMm=np.array([.002,3.]))
        policy=dict(sourceToleranceMm=.01,pairs=[dict(skinVertex=[0,1],clothVertex=[3,4])])
        retained,count=filter_witnesses(w,t,policy)
        self.assertEqual(count,1);np.testing.assert_array_equal(retained['sourceGapMm'],[3.])


if __name__=='__main__':unittest.main()
