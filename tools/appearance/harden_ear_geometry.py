"""Register source-verified native-ear index ranges without replacing authored models."""
import argparse,hashlib,json,zipfile
from pathlib import Path

def harden(catalogue,report):
    rows=json.loads(report.read_text())
    with zipfile.ZipFile(catalogue) as original:
        manifest=json.loads(original.read('appearance.json'))
        assert set(rows)==set(manifest['Models'])
        for game,recipe in manifest['Models'].items():
            row=rows[game]
            assert all(row[k]==recipe[k] for k in ['SourceHash','ResultHash'])
            recipe.update({k:row[k] for k in ['EarlessHash','HiddenEarRanges']})
        temporary=catalogue.with_suffix('.ears.zip')
        with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as output:
            for entry in original.infolist():
                if entry.filename!='appearance.json':output.writestr(entry,original.read(entry.filename))
            output.writestr('appearance.json',json.dumps(manifest,indent=2,ensure_ascii=False))
    with zipfile.ZipFile(temporary) as check:assert check.testzip() is None
    temporary.replace(catalogue)
    print('Registered',len(rows),'verified hair/face models;',sum(r['RemovedTriangles'] for r in rows.values()),'native ear triangles removed from full-mesh draws.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('catalogue',type=Path);p.add_argument('report',type=Path)
    a=p.parse_args();harden(a.catalogue,a.report)
