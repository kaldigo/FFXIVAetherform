"""Regenerate a removed stage OBJ from the retained NPZ and cleanup manifest."""
import argparse
import json
from pathlib import Path

def restore(row, destination=None):
    import numpy as np
    from clean_reference import normals
    from reference_surface import write_obj

    target = Path(destination or row['path'])
    if target.exists():
        raise FileExistsError(target)
    with np.load(row['retainedMesh'], allow_pickle=False) as mesh:
        p, t = mesh['position'], mesh['triangles']
        n = mesh['normal'] if row['normalMode'] == 'stored' else normals(p, t)[t]
        write_obj(target, p, t, n, mesh['uv'], mesh['group'])
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('path', help='Exact removed path, or all to restore every export')
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text(encoding='utf-8-sig'))['files']
    matches = [r for r in rows if args.path == 'all' or Path(r['path']).resolve() == Path(args.path).resolve()]
    if not matches:
        parser.error('No matching export in manifest')
    for row in matches:
        restore(row)
        print(row['path'])
