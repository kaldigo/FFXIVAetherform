"""Shared binding entry point for authoring and analyzed runtime."""
import argparse,json,sys
from pathlib import Path
import numpy as np
zone_path=Path(__file__).resolve().parents[2]/'tools/zone-analysis'
if zone_path.is_dir():sys.path.insert(0,str(zone_path))
from zone_binding import bind,lookup,skin_uv,boundary_lookup,reconcile_seams
from garment_analysis import digest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mesh',required=True);p.add_argument('--analysis',required=True);p.add_argument('--body-atlas',required=True);p.add_argument('--skin-uv-convention',choices=['identity','ffxiv-mirrored-skin'],default='identity');p.add_argument('--body-region');p.add_argument('--output',required=True);a=p.parse_args()
    from garment_pipeline import read_analysis
    out=Path(a.output)
    if out.exists():raise ValueError('Use a new binding output directory')
    result,report=bind(np.load(a.mesh),read_analysis(a.analysis),np.load(a.body_atlas),a.skin_uv_convention,a.body_region)
    out.mkdir(parents=True);np.savez_compressed(out/'bindings.npz',**result);report['inputHashes']={str(x):digest(x) for x in [a.mesh,a.analysis,a.body_atlas]};(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
