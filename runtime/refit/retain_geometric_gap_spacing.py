"""Preserve finite source gaps through fitting without tangential point pins."""
from pathlib import Path
import inspect,linecache,json,sys
import numpy as np
from scipy.sparse import vstack
from geometric_gap_spacing import GapRows

def linearization_position(candidate,context,reference_position=None):
    if context.get('refinementRelinearizeFiniteGaps',False):return candidate
    reference=context.get('refinementGapReferencePosition',reference_position)
    return candidate if reference is None else reference

def install(destination,minimum_only=False,include_near_endpoint_joins=False,reference_position=None):
    import zone_layers,zone_clothing_clearance
    if reference_position is not None:reference_position=np.asarray(reference_position).copy()
    dest=Path(destination);dest.mkdir(parents=True,exist_ok=True);events=[];original_apply=zone_clothing_clearance.apply
    def apply(mesh,candidate,initial,binding,zones,graph,*args,**kwargs):
        context=kwargs.get('context')
        if context is not None and len(mesh.get('boundarySpacingVertex',[])):
            fixed=binding['uvBackedVertex'].copy();skin=np.array([zones['zones'][z].get('effectiveModel',zones['zones'][z]['model'])=='skin' for z in graph['faceZone']]);fixed[np.unique(mesh['triangles'][skin])]=True
            if reference_position is not None and reference_position.shape!=candidate.shape:raise ValueError('Refinement gap reference belongs to another mesh')
            state=dict(factory=GapRows(mesh,graph),fixed=fixed,rotation=binding['bodyRotation'],lastPosition=None,stageFraction=float(binding.get('bodyMorphFraction',1.)));context['finiteMeasuredSpacing']=state
            events.append(dict(stageFraction=state['stageFraction'],sourceSpacingRows=len(mesh['boundarySpacingVertex']),toleranceMm=.002));(dest/'stages.json').write_text(json.dumps(events,indent=2))
        return original_apply(mesh,candidate,initial,binding,zones,graph,*args,**kwargs)
    for module in list(sys.modules.values()):
        for name,value in list(vars(module).items()):
            if value is original_apply:setattr(module,name,apply)
    original_rows=zone_layers.layer_rows
    def layer_rows(*args,**kwargs):
        data=original_rows(*args,**kwargs);context=kwargs.get('context')
        if not context or 'finiteMeasuredSpacing' not in context:return data
        state=context['finiteMeasuredSpacing'];q=linearization_position(args[2],context,reference_position)
        # The clearance solver updates its result array in place. Array identity
        # cannot establish that the closest-point linearization is still valid.
        if state['lastPosition'] is None or not np.array_equal(state['lastPosition'],q):
            A,target,audit=state['factory'].build(q,state['fixed'],state['rotation']);state.update(lastPosition=q.copy(),rows=(A,target));(dest/'latest-gap-audit.json').write_text(json.dumps(dict(stageFraction=state['stageFraction'],**audit),indent=2))
        A,target=state['rows']
        if minimum_only:
            # Material contour joins are attachments, not freely separating
            # cloth layers. Keep both bounds for those explicit point pairs.
            paired=np.asarray([record[0] for record in getattr(state['factory'],'pairs',[])],int)
            if include_near_endpoint_joins:paired=np.union1d(paired,state['factory'].near_endpoint_join_rows())
            extra=vstack([A,-A[paired]],format='csr');bound=np.r_[target-.002,-target[paired]-.002]
        else:extra=vstack([A,-A],format='csr');bound=np.r_[target-.002,-target-.002]
        kinds=['retained-geometric-gap']*len(bound)
        if data is None:return extra,bound,kinds
        result=(vstack([data[0],extra],format='csr'),np.r_[data[1],bound],data[2]+kinds)
        if len(data)>3:result+=(np.r_[data[3],np.full((len(bound),2),-1,int)],)
        return result
    for module in list(sys.modules.values()):
        for name,value in list(vars(module).items()):
            if value is original_rows:setattr(module,name,layer_rows)
    # Movable measured layers must satisfy the same source target checked by
    # final acceptance. Capping them to an intermediate positive spacing can
    # certify the solve while leaving the original physical row unsatisfied.
    # The solver's separate zero-authority compatibility policy still handles
    # genuinely fixed, positively separated joins.
    original=zone_layers.enforce_layers;code=inspect.getsource(original);marker="(np.array(kinds)!='triangle-layer-separation')";assert code.count(marker)==2;code=code.replace(marker,"~np.isin(kinds,['triangle-layer-separation','retained-geometric-gap','skin-clothing','independent-clothing-layer','linked-clothing-layer'])")
    for marker in ['compatible=(~used)&(current>tolerance)&(current<bound)','compatible=(authority<1e-10)&(current>tolerance)&(current<bound)']:
        assert code.count(marker)==1;code=code.replace(marker,marker+"&~np.isin(kinds,['retained-geometric-gap'])")
    name='<finite measured source gaps>';linecache.cache[name]=(len(code),None,code.splitlines(True),name);exec(compile(code,name,'exec'),zone_layers.__dict__);original.__code__=zone_layers.enforce_layers.__code__;zone_layers.enforce_layers=original
