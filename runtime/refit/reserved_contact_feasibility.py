"""Reserve part of the existing ten-second budget for feasibility polish."""
import inspect

def remaining_feasibility_budget(elapsed,setup_seconds):
    """Keep the reserved repair time when native setup cannot be interrupted."""
    return max(0.,10.-elapsed+max(0.,setup_seconds-2.))

def install():
    import compiled_contact_qp_feasible as kernel
    import zone_layers
    code=inspect.getsource(kernel.solve)
    marker='adaptive_rho_interval=50,time_limit=10.'
    assert code.count(marker)==1
    code=code.replace(marker,'adaptive_rho_interval=50,time_limit=2.')
    marker='    result=solver.solve(raise_error=False);status='
    assert code.count(marker)==1
    code=code.replace(marker,'    setup_seconds=time.perf_counter()-start\n'+marker)
    marker='remaining=10.-(time.perf_counter()-start)'
    assert code.count(marker)==1
    code=code.replace(marker,'remaining=remaining_feasibility_budget(time.perf_counter()-start,setup_seconds)')
    marker='EVENTS.append(event)'
    assert code.count(marker)==1
    code=code.replace(marker,"event.update(setupSeconds=setup_seconds,uninterruptibleSetupOverrunSeconds=max(0.,setup_seconds-2.),effectiveTimeBudgetSeconds=10.+max(0.,setup_seconds-2.));"+marker)
    namespace=dict(kernel.__dict__)
    namespace['remaining_feasibility_budget']=remaining_feasibility_budget
    exec(compile(code,'<reserve contact feasibility time>','exec'),namespace)
    zone_layers.quadratic=namespace['solve']
    return namespace['solve']
