"""Build immutable opt-in assets without writing the stable source feed."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile
from solver_package import add_solver

REPO = 'kaldigo/FFXIVAetherform'

def verify_plugin_contents(names):
    if any(name.lower().endswith(('.pmp', '.ttmp', '.ttmp2')) or name.lower().startswith('payload/') for name in names):
        raise ValueError('Penumbra body packages must be downloaded separately, not bundled with the plugin')

def release_by_tag(tag, read):
    # Drafts may be absent from the public tag endpoint even for the owner.
    rows=json.loads(read('api',f'repos/{REPO}/releases?per_page=100'))
    return next((row for row in rows if row['tag_name']==tag),None)

def candidate_manifest(built, stable, tag):
    if not re.fullmatch(r'testing-v\d+\.\d+\.\d+\.\d+', tag):
        raise ValueError('Expected an immutable testing tag')
    version = tag.removeprefix('testing-v')
    def parts(v):
        if not re.fullmatch(r'\d+\.\d+\.\d+\.\d+', v) or any(int(x)>65535 for x in v.split('.')):
            raise ValueError('Invalid assembly version')
        return tuple(map(int,v.split('.')))
    rows = [p for p in stable if p['InternalName']=='Aetherform']
    if len(rows)!=1 or built['InternalName']!='Aetherform' or parts(version)<=parts(rows[0]['AssemblyVersion']):
        raise ValueError('Testing must preserve identity and be newer than stable')
    url=f'https://github.com/{REPO}/releases/download/{tag}/Aetherform.zip'
    return dict(built,AssemblyVersion=version,DownloadLinkInstall=url,DownloadLinkUpdate=url,DownloadLinkTesting=url,
                IconUrl=f'https://raw.githubusercontent.com/{REPO}/{tag}/assets/icon.png',
                Changelog="Hidden lower panels no longer widen the waist. Closed skirts retain room for thigh movement. Small double-sided fasteners no longer push out the belt on the Far Eastern Enforcer's Robe. Smoother shading on fitted hems, including the Leisurewear High-cut Knit Top. Equipped V5 gear will refit as needed. Please check the Oracle Top with the Far Eastern Lady's Loincloth, especially when sitting and jumping.")

def main():
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--stable-feed',type=Path,required=True);p.add_argument('--publish',action='store_true');a=p.parse_args()
    root=Path(__file__).resolve().parents[1];build=root/'src/bin/Release/net10.0-windows';out=root/'artifacts/testing';out.mkdir(parents=True,exist_ok=True)
    stable=json.loads(a.stable_feed.read_text(encoding='utf-8-sig'));built=json.loads((build/'Aetherform.json').read_text(encoding='utf-8-sig'));manifest=candidate_manifest(built,stable,a.tag)
    archive=out/'Aetherform.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        add_solver(z,root,build);z.writestr('Aetherform.json',json.dumps(manifest));z.write(root/'assets/icon.png','images/icon.png')
        for name in ['Aetherform.dll','Aetherform.deps.json','AetherglassUI.dll','runtime-refit.json']:z.write(build/name,name)
    with ZipFile(archive) as z:
        verify_plugin_contents(z.namelist())
        shared_skin = ['legacy_skin.py', 'legacy.npz']
        plugin = z.read('Aetherform.dll')
        for component in shared_skin:
            if ('Aetherform.movement.'+component).encode() not in plugin:
                raise ValueError('Missing bare body Legacy component '+component)
        solver = z.read('Proteus.Refit.dll')
        for component in ['fit_queries.dll', *shared_skin, *(p.name for p in (root/'runtime/v5').glob('*.py'))]:
            if ('Aetherform.v5.'+component).encode() not in solver:
                raise ValueError('Missing embedded V5 component '+component)
        runtime = json.loads((root/'assets/refit-runtime-release.json').read_text(encoding='utf-8-sig'))
        if json.loads(z.read('runtime-refit.json')) != runtime:
            raise ValueError('Packaged runtime descriptor differs from the verified runtime release')
        if z.testzip() or json.loads(z.read('Aetherform.json'))!=manifest:raise ValueError('Archive verification failed')
    (out/'testing-release.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (out/'SHA256SUMS.txt').write_text(hashlib.sha256(archive.read_bytes()).hexdigest()+'  Aetherform.zip\n')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip();(out/'SOURCE_COMMIT.txt').write_text(commit+'\n')
    if not a.publish:return
    subprocess.run(['git','merge-base','--is-ancestor',commit,'origin/testing'],check=True)
    files=['Aetherform.zip','testing-release.json','SHA256SUMS.txt','SOURCE_COMMIT.txt']
    digests={name:'sha256:'+hashlib.sha256((out/name).read_bytes()).hexdigest() for name in files}
    def gh(*args):return subprocess.check_output(['gh',*args],text=True)
    release=release_by_tag(a.tag,gh)
    if release is not None:
        if release['draft'] or {x['name']:x.get('digest') for x in release['assets']}!=digests:
            raise ValueError('Existing candidate differs; allocate a new version')
        print('Existing immutable candidate verified');return
    notes=out/'notes.txt';notes.write_text(f'Opt-in Aetherform testing build. Stable is unchanged.\n\n{manifest["Changelog"]}\n\nSource: https://github.com/{REPO}/commit/{commit}\n')
    gh('release','create',a.tag,'--repo',REPO,'--target',commit,'--draft','--prerelease','--title','Aetherform '+a.tag,'--notes-file',str(notes))
    gh('release','upload',a.tag,'--repo',REPO,*(str(out/name) for name in files))
    release=release_by_tag(a.tag,gh)
    if release is None:raise ValueError('Uploaded draft not found')
    if {x['name']:x.get('digest') for x in release['assets']}!=digests:raise ValueError('Uploaded asset checksums differ')
    gh('release','edit',a.tag,'--repo',REPO,'--draft=false','--prerelease','--latest=false')
    print('Published testing assets; stable feed untouched')

if __name__=='__main__':main()

