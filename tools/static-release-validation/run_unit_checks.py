"""Run the relevant static-analysis, geometry and export unit checks."""
from pathlib import Path
import json
import sys
import unittest

root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root/'tests'),str(root/'runtime/refit'),str(root/'tools/zone-analysis'),str(root/'vendor/solver-libraries')]
prefixes=('test_zone_','test_source_','test_skin_','test_boundary_','test_runtime_','test_native_','test_contact_','test_reconstruction_')
files=[p for p in sorted((root/'tests').glob('test_*.py')) if p.stem.startswith(prefixes)]
suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(p.stem) for p in files)
result=unittest.TextTestRunner(verbosity=1).run(suite)
report=dict(passed=result.wasSuccessful(),tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
            skipped=len(result.skipped),modules=[p.stem for p in files])
Path(sys.argv[1]).write_text(json.dumps(report,indent=2));sys.exit(0 if result.wasSuccessful() else 1)
