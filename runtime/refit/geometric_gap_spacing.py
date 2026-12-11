"""Measure original near contacts against current finite garment surfaces."""
import numpy as np
from scipy.sparse import coo_matrix
from compare_af_bases import closest_surface
from garment_boundary_spacing import segment_parameters

class GapRows:
    def __init__(self,mesh,graph):
        self.p=mesh.get('nativeFlatPosition',mesh['position']);self.t=mesh['triangles'];self.v=mesh['boundarySpacingVertex'];self.w=mesh['boundarySpacingWeight'];self.offset=mesh['boundarySpacingOffset'];self.gap=np.linalg.norm(self.offset,axis=1);self.zone=graph['faceZone'];lookup={tuple(sorted(map(int,face))):i for i,face in enumerate(self.t)};self.points={};self.edges=[];self.pairs=[];self.source_side={}
        for row,(v,w) in enumerate(zip(self.v,self.w)):
            host_ids=v[1:] if len(v)==4 else v[3:]
            face=lookup.get(tuple(sorted(map(int,host_ids))))
            point=len(v)==6 or (abs(w[0]-1)<1e-9 and np.all(w[1:]<=1e-12) and face is not None)
            if point and face is not None:
                child_ids=v[:1] if len(v)==4 else v[:3];child_w=np.ones(1) if len(v)==4 else w[:3];z=int(self.zone[face]);self.points.setdefault(z,[]).append((row,child_ids,child_w));tri=self.p[self.t[face]];normal=np.cross(tri[1]-tri[0],tri[2]-tri[0]);normal/=max(np.linalg.norm(normal),1e-20);side=float(self.offset[row]@normal);self.source_side[row]=(np.sign(side),abs(side)>.5*self.gap[row])
            elif len(v)==4 and np.all(w[:2]>=-1e-12) and np.all(w[2:]<=1e-12):self.edges.append(row)
            elif len(np.unique(v[w>1e-12]))==1 and len(np.unique(v[w<-1e-12]))==1:self.pairs.append((row,int(v[w>1e-12][0]),int(v[w<-1e-12][0])))
            else:raise ValueError('Unrecognized measured-gap source stencil')
        self.hosts={z:np.flatnonzero(self.zone==z) for z in self.points}
        if 'sourcePosition' in mesh and 'sourceFace' in mesh:
            native=mesh['sourcePosition'];scale=np.median(np.linalg.norm(np.roll(native,-1,axis=1)-native,axis=2),axis=1);self.native_scale=np.full(len(self.p),np.inf)
            np.minimum.at(self.native_scale,self.t.ravel(),np.repeat(scale[mesh['sourceFace']],3))
        # Native stencils establish identity, join classification and side.
        # Their distances must be measured again after curved reconstruction:
        # the unchanged accepted source cannot owe a clearance correction just
        # because its interiors now follow the original smooth surface.
        self.reference_gap=self.gap.copy()
        reference=np.asarray(mesh['position'])
        A,_,_=self.build(reference,np.zeros(len(reference),bool),np.broadcast_to(np.eye(3),(len(reference),3,3)))
        # Keep wrong-side source contacts wrong-side. A distance calibration
        # never changes the native ordering or blesses a source penetration.
        self.reference_gap=np.abs(np.asarray(A@reference.ravel()))
        # A shared native contour point is an attachment, not a layer gap.
        # Independent curved scaffolds can temporarily separate its copies;
        # calibrating that separation would conflict with the shared-point
        # constraint that correctly brings them together during fitting.
        self.native_coincident_joins=[]
        for row,a,b in self.pairs:
            if self.gap[row]==0. and np.array_equal(self.p[a],self.p[b]):
                self.reference_gap[row]=0.;self.native_coincident_joins.append(row)

    def near_endpoint_join_rows(self,fraction=1e-3):
        """Source contacts within 0.1% of endpoints and native edge scale.

        These are near-coincident contour corners, rather than interior points
        on two freely sliding sheets. Preserve the measured finite distance;
        no vertices are welded and no movement weights are changed.
        """
        positive=np.maximum(self.w,0).max(1);negative=np.maximum(-self.w,0).max(1)
        endpoint=(positive>=1-fraction)&(negative>=1-fraction)
        if not hasattr(self,'native_scale'):raise ValueError('Native contour scale is required to distinguish close corners from free layer contacts')
        rows=np.arange(len(self.v));a=self.v[rows,self.w.argmax(1)];b=self.v[rows,self.w.argmin(1)]
        distance=np.linalg.norm(self.p[a]-self.p[b],axis=1)
        return np.flatnonzero(endpoint&(distance<=fraction*np.minimum(self.native_scale[a],self.native_scale[b])))

    def build(self,q,fixed,body_rotation):
        rr=[];cc=[];vv=[];distance=np.zeros(len(self.v));target=self.reference_gap.copy();compatible=0
        def append(row,vertices,weights,delta,normal=None,reference_side=None):
            nonlocal compatible
            length=float(np.linalg.norm(delta));axis=delta/max(length,1e-20);signed=length
            if normal is not None:
                source_sign,layer=self.source_side[row] if reference_side is None else reference_side
                if layer and float(delta@normal)*source_sign<0:axis=-axis;signed=-length
            if length<1e-10:
                rotation=body_rotation[self.v[row]].mean(0);axis=rotation@self.offset[row];axis/=max(np.linalg.norm(axis),1e-20)
            if np.all(fixed[np.asarray(vertices)[np.abs(weights)>1e-12]]) and signed>0:
                target[row]=signed;compatible+=1
            distance[row]=signed
            for vertex,weight in zip(vertices,weights):
                rr.extend([row]*3);cc.extend((int(vertex)*3+np.arange(3)).tolist());vv.extend((float(weight)*axis).tolist())
        for z,records in self.points.items():
            points=np.array([weights@q[ids] for _,ids,weights in records]);faces=self.hosts[z];_,hit,bary=closest_surface(points,q[self.t[faces]]);host=faces[hit]
            for index,(row,ids,weights) in enumerate(records):
                # The finite host may slide across an oriented sheet, but its
                # source layer side must not change with that lookup. Testing
                # the source child against the newly selected triangle can
                # invert the side on a curved sheet, turning a penetration
                # into a positive gap and opposing the collision constraints.
                # Outside the finite host interior, its plane cannot establish
                # penetration: a child may pass around an edge. Retain the
                # measured distance there; actual triangle crossings still
                # have their independent source-ordered collision constraints.
                # Duplicated/two-sided host sheets can have opposite winding.
                # Express the immutable measured offset in the selected source
                # host normal, rather than reusing another face's winding sign
                # or measuring a new child-to-plane displacement in the source.
                source_triangle=self.p[self.t[host[index]]];source_normal=np.cross(source_triangle[1]-source_triangle[0],source_triangle[2]-source_triangle[0]);source_normal/=max(np.linalg.norm(source_normal),1e-20)
                measured_side=float(self.offset[row]@source_normal)
                side=(np.sign(measured_side),self.source_side[row][1] and abs(measured_side)>.5*self.gap[row] and bary[index].min()>1e-7)
                vertices=np.r_[ids,self.t[host[index]]];coefficient=np.r_[weights,-bary[index]];triangle=q[self.t[host[index]]];normal=np.cross(triangle[1]-triangle[0],triangle[2]-triangle[0]);normal/=max(np.linalg.norm(normal),1e-20);delta=points[index]-bary[index]@triangle;append(row,vertices,coefficient,delta,normal,side)
        if self.edges:
            rows=np.asarray(self.edges,int);v=self.v[rows];u,s,_=segment_parameters(q[v[:,0]],q[v[:,1]],q[v[:,2]],q[v[:,3]])
            for row,vertices,a,b in zip(rows,v,u,s):
                weights=np.array([1-a,a,b-1,-b]);append(int(row),vertices,weights,weights@q[vertices])
        for row,a,b in self.pairs:append(row,np.array([a,b]),np.array([1.,-1.]),q[a]-q[b])
        A=coo_matrix((vv,(rr,cc)),shape=(len(self.v),3*len(q))).tocsr()
        return A,target,dict(sourceContacts=len(self.v),pointSurfaceContacts=sum(map(len,self.points.values())),edgeContacts=len(self.edges),pairedContourPoints=len(self.pairs),nativeCoincidentAttachmentRows=len(getattr(self,'native_coincident_joins',[])),bodyCompatibleHardContacts=compatible,maximumPhysicalGapErrorMm=float(abs(distance-target).max(initial=0)),wrongSideContacts=int((distance<0).sum()),gapReference='Accepted reconstructed source; native stencil identity and layer side retained',maximumSourceCalibrationChangeMm=float(abs(self.reference_gap-self.gap).max(initial=0)))
