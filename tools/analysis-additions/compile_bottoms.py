import sys,importlib.util,json
from pathlib import Path
r=Path.cwd();sys.path[:0]=[str(r/'FFXIVAetherform/tools/resolver-representation'),str(r/'.work/garment-source/density-python'),str(r/'.work/body-map-deps')]
import compile_operations as co
from garment_classifier.context import ModelContext
from geometry import Asset
base=r/'.work/runtime-analysis-additions-20261201';key='c0201e0824_dwn';prep=r/'.work/garment-source/remaining-89-20261118/cases'
case=json.loads((prep/key/'FFXIVAetherform/docs/source-garments/support-trial/cases.json').read_text())['cases'][0]
m=ModelContext(case,prep);a=Asset.load(base/'assets'/(key+'.json'));facts=r/'.work/garment-source/fact-contract-20261118/v26-final'/(key+'.npz')
result=co.run((case,m,a,facts,'completed-v26-corpus'),base/'compiled')
print(json.dumps(result['program']),flush=True)
