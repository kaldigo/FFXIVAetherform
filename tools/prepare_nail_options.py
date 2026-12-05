"""Extract the YAB 4.2.0 Yiggle hand choices and native paint controls for AF.

Usage: python tools/prepare_nail_options.py INPUT.pmp assets/nail-options.zip
The full YAB archive is an authoring input, never a runtime dependency.
"""
import argparse
import hashlib
import json
import posixpath
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo


def prepare(source, target):
    if source.resolve() == target.resolve():
        raise ValueError('Keep the source mod separate')
    groups, files = [], {}
    with ZipFile(source) as archive:
        lookup = {n.replace('\\', '/').lower(): n for n in archive.namelist()}
        for name in archive.namelist():
            if not name.startswith('group_'):
                continue
            group = json.loads(archive.read(name))
            if group['Name'].startswith('Hands - '):
                group['Options'] = [o for o in group['Options'] if o['Name'].startswith('Yiggle - ')]
                if {o['Name'] for o in group['Options']} != {
                    'Yiggle - Short Nails', 'Yiggle - Long Nails', 'Yiggle - Ballerina', 'Yiggle - Stabbies'
                }:
                    raise ValueError('Unexpected YAB nail options')
                group['DefaultSettings'] = 0
                for option in group['Options']:
                    for game, path in option['Files'].items():
                        path = posixpath.normpath(path.replace('\\', '/'))
                        data = archive.read(lookup[path.lower()])
                        relative = 'aetherform/nails/' + hashlib.sha256(data).hexdigest() + Path(path).suffix
                        files[relative] = data
                        option['Files'][game] = relative
                groups.append(group)
            elif group['Name'].startswith(('Fingernail Options', 'Toenail Options')):
                if group['Type'] != 'Imc':
                    raise ValueError('Expected native nail IMC controls')
                groups.append(group)
    if len(groups) != 6:
        raise ValueError('Missing nail groups')
    # Fixed timestamps make the embedded extension reproducible.
    with ZipFile(target, 'w', ZIP_DEFLATED) as output:
        for name, data in [('groups.json', json.dumps(groups).encode()), *sorted(files.items())]:
            entry = ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            output.writestr(entry, data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path)
    args = parser.parse_args()
    prepare(args.source, args.target)
