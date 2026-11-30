"""Run an isolated spatial-density fit; never edits the baseline study."""
import argparse
import json
import time
from pathlib import Path


def run(config_path, output):
    import run_garment_pipeline as pipeline
    import garment_pipeline as stages
    from adaptive_work_density import prepare
    from review_garment_batch import proposed_correction

    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(Path(config_path).read_text())
    cfg['output'] = str(out / 'geometry')
    cfg.pop('densityControl', None)
    cfg.pop('comparisonReference', None)
    path = out / 'config.json'
    path.write_text(json.dumps(cfg, indent=2))
    pipeline.prepare = prepare
    stages.safe_correction = proposed_correction
    timings = {}
    for name in ['prepare', 'analyze', 'reconstruct', 'bind', 'refit', 'postprocess', 'deform']:
        fn = getattr(pipeline, name)
        def timed(*args, _name=name, _fn=fn, **kwargs):
            start = time.perf_counter()
            try:
                return _fn(*args, **kwargs)
            finally:
                timings[_name] = time.perf_counter() - start
                (out / 'timings.json').write_text(json.dumps(timings, indent=2))
        setattr(pipeline, name, timed)
    start = time.perf_counter()
    manifest = pipeline.run(path)
    report = dict(finalMesh=manifest['finalMesh'], timings=timings,
                  highResolutionFitSeconds=time.perf_counter() - start,
                  scope='Experimental adaptive high-resolution static fit only; excludes final reduction and movement. Compare matching stages, not complete benchmark endpoints.',
                  sourceConfig=str(Path(config_path).resolve()))
    (out / 'result.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    run(a.config, a.output)
