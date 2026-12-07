"""Serial/limited-memory dispatch of the exact static runtime package."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import ctypes
import json
import os
import subprocess
import threading
import time
import sys

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT.parent/'af-static-release-validation-20261207'
manifest_path=Path(sys.argv[1]) if len(sys.argv)>1 else OUT/'reduced-set.json'
manifest=json.loads(manifest_path.read_text());lock=threading.Lock();results=[]
summary_path=OUT/(manifest_path.stem+'-summary.json') if len(sys.argv)>1 else OUT/'summary.json'
class Memory(ctypes.Structure):
    _fields_=[('length',ctypes.c_uint32),('load',ctypes.c_uint32)]+[(n,ctypes.c_uint64) for n in ['total','available','commit','commitAvailable','virtual','virtualAvailable','extended']]
def memory_ready():
    m=Memory();m.length=ctypes.sizeof(m)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.commitAvailable>2*2**30 and m.available>.75*2**30
def record(row):
    with lock:
        results.append(row)
        summary_path.write_text(json.dumps(dict(expected=len(manifest['cases']),completed=len(results),cases=results,published=False),indent=2))
        print(json.dumps(row),flush=True)
def run(row):
    output=Path(row['output']);report=output/'report.json';started=time.monotonic()
    if output.exists() and not report.is_file():
        # The two initial cold smoke tests were explicitly launched already.
        if row['tag'] not in ['swimsuit-top-v1','coatee-v1']:
            return record(dict(key=row['key'],status='interrupted-case-needs-inspection',output=str(output)))
        while not report.is_file() and time.monotonic()-started<1200:time.sleep(3)
    if not output.exists():
        while not memory_ready():
            if time.monotonic()-started>900:return record(dict(key=row['key'],status='resource-deferred'))
            time.sleep(3)
        with (OUT/(row['tag']+'.log')).open('w') as stream:
            proc=subprocess.Popen([str(Path(row['package'])/'python/python.exe'),'-B',str(ROOT/'tools/static-release-validation/case_worker.py'),row['job']],
                stdout=stream,stderr=subprocess.STDOUT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
            try:proc.wait(timeout=900)
            except subprocess.TimeoutExpired:
                subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                return record(dict(key=row['key'],status='time-budget-exceeded',output=str(output),seconds=900))
    if not report.is_file():return record(dict(key=row['key'],status='missing-worker-report',output=str(output)))
    data=json.loads(report.read_text())
    record(dict(key=row['key'],status=data['status'],error=data.get('error'),seconds=data['seconds'],
        savedStage=bool(data.get('savedStageReuse')),staticCorrection=data.get('staticCorrection'),output=str(output)))
with ThreadPoolExecutor(max_workers=2) as pool:
    for future in as_completed([pool.submit(run,row) for row in manifest['cases']]):future.result()
