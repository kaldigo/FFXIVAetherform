import sys,json
from pathlib import Path
r=Path.cwd();sys.path[:0]=[str(r/'FFXIVAetherform/tools/resolver-representation'),str(r/'.work/garment-source/density-python'),str(r/'.work/body-map-deps')]
import compile_operations as co
from garment_classifier.context import ModelContext
from geometry import Asset
b=r/'.work/runtime-analysis-additions-20261201';key='c0201e6264_top';case=json.loads((b/'dress-case.json').read_text());prep=b/'preparation/cases';m=ModelContext(case,prep);a=Asset.load(b/'assets'/(key+'.json'))
co.run((case,m,a,b/'facts'/(key+'.npz'),'current-fresh-source-analysis'),b/'compiled')
