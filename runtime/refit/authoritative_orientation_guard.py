"""Use source-aware orientation consistently in the solve and final audit."""
from pathlib import Path


def overlay(output):
    file=Path(output)/'zone_layers.py';code=file.read_text()
    old='if source_ok and np.isfinite(trial).all() and np.all(np.sum(normal[valid]*reference[valid],axis=1)>1e-6*np.sum(reference[valid]**2,axis=1)):break'
    new='if source_ok and np.isfinite(trial).all() and (source_projection is not None or np.all(np.sum(normal[valid]*reference[valid],axis=1)>1e-6*np.sum(reference[valid]**2,axis=1))):break'
    assert code.count(old)==1
    code=code.replace(old,'# An already distorted candidate is not an independent orientation\n            # reference. With a transported source field, the unchanged source\n            # guard above and final source-aware audit own orientation.\n            '+new)
    file.write_text(code)
