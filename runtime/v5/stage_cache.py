"""Content-addressed stage artifacts. Never reuse a path from an older job."""

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import os
import sys
import tempfile
import time
import zipfile
import numpy as np
import scipy
from batch import write
import body_inputs

HERE = Path(__file__).resolve().parent
ENGINE = body_inputs.asset("engine")
SCHEMA = 1
LIMIT = 384 * 1024**2
ANALYSIS = (
    "snapshot.json",
    "reference.npz",
    "prep.json",
    "broad/skin9.npz",
    "broad/zone9.npz",
    "broad/zones9.json",
    "broad/routed9.json",
    "broad/field9.json",
    "broad/case9.npz",
)
ANALYZERS = (
    "scene",
    "zone_window",
    "body_inputs",
    "shape_audit521",
    "details",
    "route",
    "movement_analysis",
    "leg_zone",
    "prepare",
    "batch",
)
MOVEMENT_ONLY = {
    "adjacent_motion",
    "bound_motion",
    "skirt_span",
    "support_basis",
    "whole_response",
    "leg_envelope",
    "yoke_response",
    "cuff_response",
    "equipment_motion",
    "material_traits",
    "flex_reserve",
    "sheet_curvature",
}
WRITER_ONLY = {"native_payload", "append_section", "skin_partition", "surface_normals"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(obj):
    return sha(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


@lru_cache(None)
def content(path):
    return sha(Path(path).read_bytes())


def files(paths):
    return sorted((p.name, content(p)) for p in paths if p.is_file())


def modules(names):
    return sorted((name, content(HERE / (name + ".py"))) for name in names)


def analysis_key(item):
    snap = json.loads(Path(item["path"]).read_bytes())
    actual = content(snap.pop("sourcePath"))
    if actual != item["hash"] or actual != snap["sha256"]:
        raise ValueError("Source changed since inspection")
    cfg = body_inputs.selected()
    stock = {k: content(v) for k, v in cfg["originals"].items()}
    return digest(
        [
            SCHEMA,
            sys.version,
            np.__version__,
            scipy.__version__,
            actual,
            snap,
            stock,
            item["nativeEvidence"],
            item["mask"],
            item["slot"],
            item["id"],
            cfg["sourceModel"],
            modules(ANALYZERS),
            files(ENGINE.glob("*.py")),
            files((ENGINE / "tools/zone-analysis").glob("*.py")),
        ]
    )


def traits_key(parent):
    return digest(
        [
            parent,
            modules(MOVEMENT_ONLY | {"free_response", "panel_response", "shell_fit", "fit", "skirt_span"}),
        ]
    )


def fitting_key(parent, item):
    cfg = body_inputs.selected()
    body = Path(cfg["geometry"])
    inputs = [body / (name + ".npz") for name in ("body", "fitting", "atlas", "hands", "feet")]
    inputs.extend((Path(cfg["skeleton"]), HERE / "fit_queries.dll"))
    scripts = (p for p in HERE.glob("*.py") if p.stem not in MOVEMENT_ONLY | WRITER_ONLY)
    return digest(
        [
            parent,
            files(inputs),
            files(scripts),
            files(Path(cfg["runtime"]).glob("*.py")),
            cfg["layout"],
            cfg["matrices"],
            cfg.get("pivotDeltas"),
            cfg.get("equipmentParents"),
            item.get("eq"),
        ]
    )


def movement_key(fitted, traits):
    return digest([fitted, traits, modules(MOVEMENT_ONLY)])


def trim(root):
    # Prefer keeping analysis across solver updates. Only evict our own archives.
    entries = []
    total = 0
    for stage in ("movement", "fit", "analysis", "traits"):
        for path in (root / stage).glob("??/*.zip"):
            if len(path.stem) != 64 or not all(c in "0123456789abcdef" for c in path.stem):
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            total += stat.st_size
            entries.append(
                (stat.st_mtime + (3600 if stage in ("analysis", "traits") else 0), stat.st_size, path)
            )
    for _, size, path in sorted(entries):
        if total <= LIMIT:
            break
        try:
            path.unlink()
            total -= size
        except OSError:
            pass


@contextmanager
def exclusive(path):
    # Per-key lock is released by Windows even after an interrupted process.
    # If another job takes too long, compute privately instead of blocking.
    import msvcrt

    with path.open("a+b") as f:
        until = time.monotonic() + 2
        while True:
            try:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() >= until:
                    raise TimeoutError("Cache busy")
                time.sleep(0.12)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def unpack(path, k, names):
    with zipfile.ZipFile(path) as f:
        if sorted(f.namelist()) != sorted((*names, "manifest")):
            raise ValueError("Artifact list")
        if any(i.file_size > 128 * 2**20 for i in f.infolist()):
            raise ValueError("Artifact too large")
        manifest = json.loads(f.read("manifest"))
        data = {n: f.read(n) for n in names}
        if manifest != [k, {n: sha(v) for n, v in data.items()}]:
            raise ValueError("Artifact check")
        return data


def publish(path, k, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as f:
            for n, v in data.items():
                f.writestr(n, v)
            f.writestr("manifest", json.dumps([k, {n: sha(v) for n, v in data.items()}]))
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class Cache:
    def __init__(self, folder, enabled=True):
        self.folder = folder
        path = body_inputs.selected().get("checkpoints")
        self.root = Path(path) if path else None
        self.enabled = enabled and self.root is not None
        self.log = {}

    def run(self, name, make_key, names, generate, restore):
        st = time.perf_counter()
        record = self.log[name] = {"status": "off"}
        key = None
        try:
            if self.enabled:
                from contextlib import ExitStack

                with ExitStack() as stack:
                    try:
                        key = make_key()
                        record.update(key=key, status="miss")
                        path = self.root / name / key[:2] / (key + ".zip")
                        path.parent.mkdir(exist_ok=True, parents=True)
                        stack.enter_context(exclusive(path.parent / "write.lock"))
                    except (OSError, ImportError) as ex:
                        record.update(status="unavailable", reason=str(ex))
                        self.enabled = False
                    else:
                        if path.exists():
                            try:
                                data = unpack(path, key, names)
                                result = restore(data)
                            except (
                                OSError,
                                ValueError,
                                zipfile.BadZipFile,
                                KeyError,
                                EOFError,
                                RuntimeError,
                            ) as ex:
                                record.update(status="repaired", reason=str(ex))
                            else:
                                record["status"] = "hit"
                                return result
                        result, data = generate(True)
                        try:
                            publish(path, key, data)
                        except OSError as ex:
                            record.update(status="write failed", reason=str(ex))
                        return result
            return generate(False)[0]
        finally:
            record["seconds"] = time.perf_counter() - st

    def analyse(self, e, generate):
        def compute(store):
            generate()
            return None, {n: (self.folder / n).read_bytes() for n in ANALYSIS} if store else None

        def restore(data):
            # Rebind captures to their verified, current location. A cached
            # source path may already have been removed by the job cleaner.
            snap = json.loads(data["snapshot.json"])
            snap["sourcePath"] = json.loads(Path(e["path"]).read_bytes())["sourcePath"]
            data["snapshot.json"] = json.dumps(snap).encode()
            for n, v in data.items():
                p = self.folder / n
                p.parent.mkdir(exist_ok=True)
                p.write_bytes(v)
            prep = json.loads(data["prep.json"])
            write(self.folder / "prep.json", dict(prep, seconds=0, cached=True))

        self.run("analysis", lambda: analysis_key(e), ANALYSIS, compute, restore)

    def traits(self, e):
        from material_traits import analyse

        entry = "broad/material9.json"

        def compute(store):
            data = analyse(self.folder, e["slot"])
            (self.folder / entry).write_bytes(data)
            return None, {entry: data} if store else None

        def restore(files):
            (self.folder / entry).write_bytes(files[entry])

        self.run("traits", lambda: traits_key(self.log["analysis"]["key"]), (entry,), compute, restore)

    def mesh(self, name, key, solve):
        import io

        def compute(store):
            sol, z = solve()
            if not store:
                return (sol, z), None
            buf = io.BytesIO()
            np.savez(buf, **z)
            meta = dict(sol, saved=None)
            return (sol, z), {"meta": json.dumps(meta, allow_nan=False).encode(), "mesh": buf.getvalue()}

        def restore(data):
            sol = json.loads(data["meta"])
            stage = "fitted" if name == "fit" else sol["stage"]
            if stage not in ("fitted", "generated", "material"):
                raise ValueError("Invalid checkpoint stage")
            dest = self.folder / stage / "fit.npz"
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(data["mesh"])
            with np.load(dest) as f:
                z = dict(f)
            sol.update(saved=str(dest), stage=stage)
            for field in ("seconds", "surfaceSeconds", "smoothingSeconds", "materialSeconds"):
                if field in sol:
                    sol[field] = 0.0
            if "recut" in sol:
                sol["recut"]["seconds"] = 0.0
            return sol, z

        return self.run(name, key, ("meta", "mesh"), compute, restore)

    def finish(self, sol):
        if self.enabled:
            try:
                trim(self.root)
            except OSError:
                pass
        sol["stages"] = self.log
        write(self.folder / "stages.json", self.log)
