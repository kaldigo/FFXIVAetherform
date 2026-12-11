"""Independently re-audit emitted geometry after the local correction."""
from pathlib import Path
import sys,json,os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
root=Path(__file__).resolve().parents[2];out=root.parent/'af-static-release-validation-20261207'
package=out/'package-final/runtime';sys.path[:0]=[str(package/'engine'),str(package/'engine/solver-libraries'),str(Path(__file__).resolve().parent)]
from runtime_solver import bootstrap,configure
report=json.loads(Path(sys.argv[1]).read_text());case=Path(report['geometryCase']);cfg=json.loads((case/'config.json').read_text())
audit=case/'post-correction-initialization';bootstrap(audit);configure(cfg,audit)
from revalidate_static import check
result=check(case,cfg,report['geometryResult'],case)
(case/'post-correction-validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
