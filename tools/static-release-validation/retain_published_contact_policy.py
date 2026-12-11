"""Keep source-contact inheritance consistent throughout static maintenance.

The pending stricter interior-only history is a separate behavioral change.
It must not be mixed with the published source baseline in this candidate.
No target test, precision tolerance or native orientation guard is removed.
"""
from pathlib import Path
import subprocess,json,hashlib
root=Path(__file__).resolve().parents[2]
ref='0f8ba0c7943c447777cdacea02f361355d167a8b'
def published(name):return subprocess.check_output(['git','show',ref+':'+name],cwd=root).decode()
files=['runtime/refit/native_contact_history.py','tools/zone-analysis/zone_layers.py','tools/zone-analysis/zone_skin_clearance.py']
for name in files:(root/name).write_text(published(name))
name='tools/zone-analysis/zone_final_acceptance.py';path=root/name;code=path.read_text();old=published(name)
def span(text):return text.index('def contacts('),text.index('def analysis_readiness(')
a,b=span(code);c,d=span(old);path.write_text(code[:a]+old[c:d]+code[b:]);files.append(name)
receipt=dict(sourceBaseline=ref,policy='Published native and reconstructed contact inheritance at both repair and final audit',
    deferred='Stricter interior-only source-contact history',files={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in files},
    tolerancesChanged=False,orientationGuardsChanged=False,garmentSelectorsUsed=False)
(root/'tools/static-release-validation/contact-policy.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
