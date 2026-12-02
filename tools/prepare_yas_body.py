"""Prepare the YAS-only testing body, preserving authored Yiggle option names."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from prepare import references


def prepare(source, output):
    if source.resolve() == output.resolve():
        raise ValueError('Use a separate output package')
    with ZipFile(source) as archive:
        meta = json.loads(archive.read('meta.json'))
        skeleton = next(g for g in meta['Groups'] if g['Name'] == 'Yet Another Skeleton')
        default = next(o for o in skeleton['Options'] if o['Name'] == 'Animation/General Usage')
        # Keep YAS present even if an imported setting has no selected option.
        meta['DefaultData']['Files'].update(default['Files'])
        skeleton['Options'] = [o for o in skeleton['Options'] if o['Files']]
        skeleton['DefaultSettings'] = next(i for i, o in enumerate(skeleton['Options']) if o['Name'] == default['Name'])
        for group in meta['Groups']:
            if not group['Name'].startswith(('Chest - ', 'Legs - ', 'Hands - ', 'Feet - ')):
                continue
            default_name = group['Options'][group['DefaultSettings']]['Name']
            group['Options'] = [o for o in group['Options'] if o['Name'] == 'None' or o['Name'].startswith('Yiggle - ')]
            group['DefaultSettings'] = next(i for i, o in enumerate(group['Options']) if o['Name'] == default_name)
        meta['Description'] += '\nYAS-only testing revision: no skeleton Off option or non-Yiggle body variants. Animation/general YAS is required by default; posing YAS remains selectable.'
        meta['Author'] += '; YAS Tre breast weights by skateboards'
        output.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(output, 'w', ZIP_DEFLATED, compresslevel=4) as dest:
            dest.writestr('meta.json', json.dumps(meta, ensure_ascii=False, indent=2).encode())
            for name in sorted(set(references(meta))):
                dest.writestr(name, archive.read(name))
    print('Prepared YAS-only testing body:', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
