"""Install the full-corpus-tested general solver in one isolated worker process."""
import os, sys
from pathlib import Path
_configured = False
_bootstrap_engine = None
CONTACT_PIPELINE_VERSION = 1

def bootstrap(case):
    global _bootstrap_engine
    if _bootstrap_engine is not None:
        return _bootstrap_engine
    loaded=[name for name in ('reference_surface','zone_refit','zone_layers') if name in sys.modules]
    if loaded:
        raise RuntimeError('Solver must initialize before geometry imports: '+', '.join(loaded))
    engine = Path(__file__).resolve().parent
    # Source checkout and relocated archive expose the same immutable input layout.
    if not (engine/'tools/zone-analysis').is_dir():
        engine = engine.parents[1]
    sys.path.append(str(engine/'solver-libraries'))
    case = Path(case)
    case.mkdir(parents=True,exist_ok=True)
    from pair_guard_overlay import build
    overlay=build(engine,case/'solver-overlay');file=overlay/'zone_layers.py';code=file.read_text().replace('from contact_pair_feasibility import incompatible_pair','from contact_pair_feasibility_fast import incompatible_pair').replace('solver_error=str(error);break','solver_error=str(error);requires_smaller=solver_error.startswith("Contact solve requests smaller morph step:");break')
    marker='    energy=diags(np.maximum(mass,1e-6))+18.**2*K';assert code.count(marker)==1
    file.write_text('native_alias_basis=lambda B,frozen,q:B\n'+code.replace(marker,'    B=native_alias_basis(B,frozen,q)\n'+marker))
    from nonlinear_contact_guard import overlay as nonlinear_overlay
    nonlinear_overlay(overlay/'zone_layers.py')
    from continuation_applied_step import overlay as continuation_overlay
    continuation_overlay(engine,overlay)
    from native_variant_contacts import overlay as visibility_overlay
    visibility_overlay(overlay/'zone_skin_clearance.py')
    from validated_skin_reference import overlay as skin_reference_overlay
    skin_reference_overlay(engine,overlay)
    from layered_support_families import overlay as support_overlay
    support_overlay(engine,overlay)
    from inactive_native_normals import overlay as inactive_overlay
    inactive_overlay(engine,overlay,case/'inactive-native-normals')
    from inherited_pair_cache import overlay as inherited_overlay
    inherited_overlay(overlay)
    from selective_finite_contact_witnesses import overlay as finite_contact_overlay
    finite_contact_overlay(overlay)
    from authoritative_orientation_guard import overlay as authoritative_orientation_overlay
    authoritative_orientation_overlay(overlay)
    from unit_orientation_reference import overlay as unit_orientation_overlay
    unit_orientation_overlay(overlay)
    from joint_support_rims import overlay as joint_support_overlay
    joint_support_overlay(overlay)
    sys.path[:0]=[str(overlay),str(engine/'runtime/refit'),str(engine/'tools/zone-analysis')]
    from source_normal_domains import overlay as normal_domains_overlay
    normal_domains_overlay(engine,overlay)
    from source_normal_domains import install as normal_domains_install
    normal_domains_install()
    import zone_layers,zone_refit
    # zone_refit now lives in a per-case overlay; its parents are not the engine.
    import shared_surface_orientation
    _build_orientation=shared_surface_orientation.build
    shared_surface_orientation.build=lambda _unused:_build_orientation(engine)

    _bootstrap_engine = engine
    return engine


def configure(config, case):
    global _configured
    if _configured:
        raise RuntimeError('One analyzed fit is allowed per isolated runtime worker')
    _configured = True
    engine = bootstrap(case)
    case = Path(case)
    import zone_layers, zone_refit
    from runtime_mesh_io import install as mesh_io
    mesh_io(case)
    from radius_binned_crossing_cache import install as radius_bins
    radius_bins(case/'radius-binned-crossing-cache')
    from compiled_contact_qp_feasible import solve
    zone_layers.quadratic=solve
    from physical_sheet_analysis_v2 import install as physical
    physical(case/'physical-sheet-analysis')
    from native_skin_interpolants import install as skin_interpolants
    skin_interpolants(case/'native-skin-interpolants')
    from validated_skin_reference import install as skin_reference
    skin_reference(case/'validated-skin-reference')
    from body_distance_density import install as density
    from native_source_coherence import install as coherence
    from mapped_skin_tessellation import install as tessellation
    from dense_physical_sheet_coherence_v13 import install as dense
    from density_calibration_bounds import install as density_brackets
    density_brackets(engine)
    density(config['bodyAtlas'],floor=8.);coherence(case/'source-coherence')
    dense(case/'physical-sheet-analysis/correspondence.npz',case/'dense-physical-sheet')
    from source_safe_alignment import install as source_safe_alignment
    source_safe_alignment(case/'source-safe-alignment',case/'physical-sheet-analysis/correspondence.npz')
    tessellation(config['bodyAtlas'],case/'mapped-skin-tessellation')
    from physical_contact_space import install as physical_patch
    physical_patch(case/'physical-sheet-analysis/correspondence.npz',case/'physical-contact-patch')
    from layered_support_families import install as support_families
    support_families(case/'layered-support-families')
    from attachment_sample_compatibility import install as attachment_samples
    attachment_samples(engine,case/'physical-sheet-analysis/correspondence.npz',case/'attachment-sample-compatibility')
    original=zone_refit.refit
    def refit(prepared,*args,**kwargs):
        from native_alias_contact import install as aliases
        aliases(Path(prepared)/'source.npz',case/'native-contact-bounds')
        import json
        from native_variant_contacts import install as visibility
        cfg=config;states=config.get('nativeVisibilityStates',[])
        visibility(prepared,cfg['snapshot'],states,case/'native-variant-contacts')
        from contact_frame_jacobian import install as contact_jacobian
        contact_jacobian(engine,prepared,case/'contact-frame-jacobian',full_separation=True)
        from selective_finite_contact_witnesses import install as finite_contacts
        finite_contacts(engine,prepared,case/'finite-projected-contacts')
        from native_contact_history import install as native_history
        native_history(prepared,case/'native-contact-history')
        from physical_contact_ownership import install as physical_contacts
        physical_contacts(prepared,case/'physical-sheet-analysis/correspondence.npz',case/'physical-contact-ownership')
        from joint_support_rims import install as joint_support
        joint_support(prepared,cfg['zoneBodyReference'],case/'joint-support-assemblies')
        return original(prepared,*args,**kwargs)
    zone_refit.refit=refit
    import zone_continuation
    from compiled_source_qp import install as compiled_source_solver
    compiled_source_solver(case/'compiled-source-qp')
    from native_precision_contact_neighborhood import install as precision_join
    precision_join(case/'native-precision-contact-neighborhood')
    from analyzed_contact_pipeline import install as analyzed_contacts
    analyzed_contacts(config,case)
