"""One normalized stock model to a native writer job. No pose samples are used."""

import json
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from body_inputs import selected


def run(job, cfg, item):
    from batch import write
    from prepare import prepare

    before = perf_counter()
    connections = prepare(cfg, item)
    from scene import analyse
    from stage_cache import Cache, fitting_key, movement_key
    from fit_queries import session
    import early_sheet
    from independent import export

    timings = {"body": perf_counter() - before}
    now = perf_counter()

    def stage(name):
        nonlocal now
        stamp = perf_counter()
        timings[name] = stamp - now
        now = stamp
        print(f"V5 {name} {timings[name]:.3f}s", flush=True)

    write(job / "input.json", item)
    cache = Cache(job)
    cache.analyse(item, lambda: analyse(item, job))
    stage("analysis")
    cache.traits(item)
    stage("traits")
    with session(facing=True):
        carriers = early_sheet.carrier_map(item, job)
        result, mesh = cache.mesh(
            "fit",
            lambda: fitting_key(cache.log["analysis"]["key"], item),
            lambda: early_sheet.build(item, job, carriers),
        )
        stage("fit")
        result, mesh = cache.mesh(
            "movement",
            lambda: movement_key(cache.log["fit"]["key"], cache.log["traits"]["key"]),
            lambda: early_sheet.movement(job, item, result, mesh),
        )
        stage("movement")
        folder = job / "output"
        folder.mkdir()
        result["export"] = export(item, job, mesh, folder, complete_slot=True)
        stage("prepareWrite")
    cache.finish(result)
    print("V5 checkpoints", {name: data["status"] for name, data in cache.log.items()}, flush=True)
    result.update(
        status="native-export-payload",
        geometryMethod="material-v5",
        connections=connections,
        timings=timings,
        nativePayload=str(folder / "job.af5"),
    )
    write(folder / "result.json", result)


def main():
    cfg = selected()
    engine = Path(cfg["engine"])
    sys.path.extend(
        str(p) for p in (engine, engine / "solver-libraries", engine / "tools/zone-analysis", cfg["runtime"])
    )
    run(Path(sys.argv[1]).parent, cfg, cfg["item"])


if __name__ == "__main__":
    main()
