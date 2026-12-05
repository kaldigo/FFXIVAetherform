"""Backtrack the morph distance actually attempted after endpoint clamping."""
from pathlib import Path

def overlay(engine,output):
    source=(Path(engine)/'tools/zone-analysis/zone_continuation.py').read_text()
    old='            step*=.5';new='            step=.5*(next_alpha-alpha)'
    assert source.count(old)==1;source=source.replace(old,new)
    old='step=float(step),accepted=bool(complete)';new='step=float(step),appliedStep=float(next_alpha-alpha),accepted=bool(complete)'
    assert source.count(old)==1;source=source.replace(old,new)
    (Path(output)/'zone_continuation.py').write_text(source)
