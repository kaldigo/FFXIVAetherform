"""Author and validate the data-only custom-fits branch. Uses Python's standard library."""
import argparse
import hashlib
import gzip
import json
import math
import re
import shutil
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def asset_path(root, relative):
    assert isinstance(relative, str) and 0 < len(relative) < 240
    assert all(re.fullmatch(r"[a-zA-Z0-9_.-]+", p) and p not in (".", "..") for p in relative.split("/")), relative
    path = (root / relative).resolve()
    assert path.is_relative_to(root.resolve()), relative
    return path


def validate_morph(data, base):
    limit = 32 * 1024 * 1024
    assert len(data) <= limit
    import io
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
        raw = stream.read(limit + 1)
    assert len(raw) <= limit
    morph = json.loads(raw)
    assert morph['Schema'] == 1 and morph['BaseSha256'] == digest(base)
    vertices = morph['Vertices']
    assert isinstance(vertices, list) and len(vertices) <= 262144
    seen = set()
    for v in vertices:
        assert type(v['Mesh']) is int and v['Mesh'] >= 0
        assert type(v['Index']) is int and v['Index'] >= 0
        key = (v['Mesh'], v['Index'])
        assert key not in seen
        seen.add(key)
        for field, length in [('DeltaMm', 3), ('Rotation', 4)]:
            assert isinstance(v[field], list) and len(v[field]) == length
            assert all(type(x) in (int, float) and math.isfinite(x) for x in v[field])
        assert abs(sum(x*x for x in v['Rotation']) - 1) <= .001


def validate(root, build=False):
    entries = []
    keys = set()
    ids = set()
    for path in sorted((root / "recipes").rglob("*.json")):
        data = path.read_bytes()
        r = json.loads(data)
        assert r["Schema"] in (1, 2, 3)
        assert re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", r["Id"])
        match = re.fullmatch(r"chara/equipment/e(\d{4})/model/c(\d{4})e\1_(top|dwn|glv|sho)\.mdl", r["GamePath"])
        assert match and match[1] not in ("0000", "9903")
        assert match[2] in ("0101", "0201", "0401", "0601", "0801", "1001", "1401", "1601", "1801")
        assert r["SourceKind"] in ("vanilla", "family")
        fit_kind = r.get("FitKind", "manual")
        source_body = r.get("SourceBody", "")
        assert fit_kind in ("manual", "automatic")
        assert isinstance(source_body, str) and (not source_body or re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9 _+.-]{0,59}", source_body))
        assert re.fullmatch(r"[0-9a-f]{64}", r["SourceHash"])
        key = (r["GamePath"], r["SourceKind"], r["SourceHash"])
        assert key not in keys and r["Id"] not in ids, "Duplicate source/recipe"
        keys.add(key)
        ids.add(r["Id"])
        variants = r.get("Variants", [])
        assert len(variants) <= 32 and len({v["Id"] for v in variants}) == len(variants)
        assert r.get("Default") is not None or variants
        for v in variants + ([r["Default"]] if r.get("Default") is not None else []):
            assert re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", v["Id"])
            assert isinstance(v["Name"], str) and v["Name"].strip() and len(v["Name"]) <= 100
            baked = v.get("Baked", [])
            assert isinstance(baked, list) and len(baked) <= 128
            assert not baked or (r["Schema"] in (2, 3) and r["SourceKind"] == "vanilla")
            fit_keys = set()
            for f in baked:
                assert f["Chest"] in ("XS", "Small", "Medium", "Large") and f["Legs"] in ("Medium", "Large")
                flags = f["LegOptions"]
                assert len(flags) == len(set(flags)) and set(flags) <= {"Hip Dips", "Soft Butt"}
                key = (f["Chest"], f["Legs"], tuple(sorted(flags)))
                assert key not in fit_keys, "Ambiguous finished fit"
                fit_keys.add(key)
                assert set(f["Targets"]) == {"_top", "_dwn"}
                assert all(isinstance(h, list) and 1 <= len(h) <= 8 and
                           all(isinstance(x, str) and re.fullmatch(r"[0-9a-f]{64}", x) for x in h)
                           for h in f["Targets"].values())
                a = f["Mesh"]
                b = asset_path(root, a["Path"]).read_bytes()
                assert re.fullmatch(r"[0-9a-f]{64}", a["Sha256"]) and digest(b) == a["Sha256"]
                assert len(b) <= 64 * 1024 * 1024
                if a := f.get("Morph"):
                    assert r["Schema"] == 3
                    morph = asset_path(root, a["Path"]).read_bytes()
                    assert re.fullmatch(r"[0-9a-f]{64}", a["Sha256"]) and digest(morph) == a["Sha256"]
                    validate_morph(morph, b)
            for field in ("Mesh", "Classification"):
                if a := v.get(field):
                    assert field != "Classification" or r["SourceKind"] == "vanilla"
                    b = asset_path(root, a["Path"]).read_bytes()
                    assert re.fullmatch(r"[0-9a-f]{64}", a["Sha256"]) and digest(b) == a["Sha256"]
                    assert len(b) <= 64 * 1024 * 1024
            edits = v.get("Edits", [])
            assert len(edits) <= 4096
            for e in edits:
                assert isinstance(e["Mesh"], int) and e["Mesh"] >= 0
                assert e["Vertices"] and all(isinstance(i, int) and i >= 0 for i in e["Vertices"])
                assert e.get("DeltaMm") is not None or e.get("Weights") is not None
                if (d := e.get("DeltaMm")) is not None:
                    assert len(d) == 3 and all(isinstance(n, (int, float)) and abs(n) < float("inf") for n in d)
                if (w := e.get("Weights")) is not None:
                    assert w and all(n and isinstance(v, (int, float)) and 0 < v < float("inf") for n, v in w.items())
        entries.append(dict(Id=r["Id"], GamePath=r["GamePath"], SourceKind=r["SourceKind"],
                            SourceHash=r["SourceHash"], Recipe=path.relative_to(root).as_posix(), Sha256=digest(data),
                            FitKind=fit_kind, SourceBody=source_body or ("Vanilla" if r["SourceKind"] == "vanilla" else "YAB")))
    index = dict(Schema=1, Entries=entries)
    if build:
        (root / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    else:
        assert json.loads((root / "index.json").read_bytes()) == index, "Index is stale; run index"
    print(f"Validated {len(entries)} custom fit recipes and their asset checksums.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("new", "index", "check"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--id")
    parser.add_argument("--game-path")
    parser.add_argument("--kind", choices=("vanilla", "family"))
    parser.add_argument("--fit-kind", choices=("manual", "automatic"), default="manual")
    parser.add_argument("--source-body", help="Source topology family (defaults to Vanilla or YAB)")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--mesh", type=Path)
    parser.add_argument("--rules", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.command == "new":
        assert args.id and args.game_path and args.kind and args.source
        assert re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", args.id)
        plan = dict(Id="default", Name="Corrected", Edits=json.loads(args.rules.read_bytes()) if args.rules else [])
        if args.mesh:
            data = args.mesh.read_bytes()
            relative = "meshes/" + digest(data) + ".mdl"
            target = asset_path(root, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.mesh, target)
            plan["Mesh"] = dict(Path=relative, Sha256=digest(data))
        r = dict(Schema=1, Id=args.id, GamePath=args.game_path, SourceKind=args.kind,
                 FitKind=args.fit_kind, SourceBody=args.source_body or ("Vanilla" if args.kind == "vanilla" else "YAB"),
                 SourceHash=digest(args.source.read_bytes()), Default=plan, Variants=[])
        path = root / "recipes" / (args.id + ".json")
        path.parent.mkdir(exist_ok=True)
        with path.open("x", encoding="utf-8") as file:
            file.write(json.dumps(r, indent=2) + "\n")
    validate(root, build=args.command != "check")


if __name__ == "__main__":
    main()
