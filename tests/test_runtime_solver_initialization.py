"""Late solver setup must fail rather than silently miss geometry overrides."""
import subprocess,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

class SolverInitialization(unittest.TestCase):
    def test_preloaded_geometry_is_explicitly_rejected(self):
        code="""import sys,tempfile,types
sys.path.insert(0,sys.argv[1])
from runtime_solver import bootstrap
sys.modules['reference_surface']=types.ModuleType('reference_surface')
try:bootstrap(tempfile.mkdtemp())
except RuntimeError as e:assert 'before geometry imports' in str(e)
else:raise AssertionError('Late initialization was silently accepted')
"""
        subprocess.run([sys.executable,'-B','-c',code,str(ROOT/'runtime/refit')],check=True)

if __name__=='__main__':unittest.main()
