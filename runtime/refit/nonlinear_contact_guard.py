"""Stop a stalled contact linearization and use existing morph continuation."""
from pathlib import Path

def overlay(file):
    path=Path(file);source=path.read_text();marker='        steps.append(scale)'
    assert source.count(marker)==1
    source=source.replace(marker,marker+'''
        # With an unchanged orientation active set, twelve backtracking
        # halvings cannot close a material deficit within this local budget.
        # Keep the accepted surface and ask the existing morph continuation
        # for a smaller step; no clearance or orientation bound is relaxed.
        if scale<=1/4096 and maximum>100*tolerance and int(orientation_active.sum())==previous_active:
            solver_error="Nonlinear contact step stalled; requires smaller morph step"
            requires_smaller=True
            break''')
    path.write_text(source)
