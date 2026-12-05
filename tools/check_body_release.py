"""Verify the separately distributed body asset against the testing descriptor."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from prepare import references


def check(package, descriptor):
    spec = json.loads(descriptor.read_text(encoding='utf-8'))
    if package.stat().st_size != spec['size']:
        raise ValueError('Body package size does not match the release descriptor')
    if hashlib.sha256(package.read_bytes()).hexdigest() != spec['sha256']:
        raise ValueError('Body package checksum does not match the release descriptor')
    if '/releases/download/body-testing-' not in spec['url'] or not spec['url'].endswith('/Aetherform.pmp'):
        raise ValueError('Testing body must use its separate testing release asset')
    with ZipFile(package) as archive:
        if archive.testzip():
            raise ValueError('Body archive is corrupt')
        meta = json.loads(archive.read('meta.json'))
        if meta['Name'] != 'Aetherform' or meta['Version'] != spec['version']:
            raise ValueError('Body metadata version does not match the plugin release descriptor')
        missing = set(references(meta))-set(archive.namelist())
        if missing:
            raise ValueError('Missing body assets: '+str(sorted(missing)))
        skeleton = next(g for g in meta['Groups'] if g['Name'] == 'Yet Another Skeleton')
        if any(not o['Files'] for o in skeleton['Options']):
            raise ValueError('YAS-only body still allows the skeleton to be disabled')
        animation = next(o for o in skeleton['Options'] if o['Name'] == 'Animation/General Usage')
        if any(meta['DefaultData']['Files'].get(p) != v for p, v in animation['Files'].items()):
            raise ValueError('YAS is not installed by default')
        for group in meta['Groups']:
            if group['Name'].startswith(('Chest - ', 'Legs - ', 'Hands - ', 'Feet - ')):
                if any(o['Name'] != 'None' and not o['Name'].startswith('Yiggle - ') for o in group['Options']):
                    raise ValueError('YAS-only body still contains a non-Yiggle body choice')
    print(f"Verified separate testing body {spec['version']}: version, checksum, size and all mod file references.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package', type=Path)
    parser.add_argument('--descriptor', type=Path, default=Path(__file__).resolve().parents[1]/'assets/body-release.json')
    args = parser.parse_args()
    check(args.package, args.descriptor)
