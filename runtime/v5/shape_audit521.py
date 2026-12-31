import json
import hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def mesh(meta):
    s = read(meta)
    raw = Path(s["sourcePath"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != s["sha256"].lower():
        raise ValueError("MDL changed " + str(meta))
    for m in s["levels"][0]["meshes"]:
        if not m["indexCount"]:
            continue

        def col(k):
            f = next(q for q in m["fields"] if q["usage"] == k and q["usageIndex"] == 0)
            dtype, n = {2: ("<f4", 3), 3: ("<f4", 4), 14: ("<f2", 4), 5: ("u1", 4), 17: ("u1", 8)}[f["type"]]
            return np.ndarray(
                (m["vertexCount"], n), dtype, raw, f["offset"], (f["stride"], np.dtype(dtype).itemsize)
            )

        x = col(0).astype(float) * 1000
        t = np.frombuffer(raw, "<u2", m["indexCount"], m["indexOffset"]).reshape(-1, 3).astype(int)
        w = col(1) / 255.0
        idx = col(2).astype(int)
        idx[w == 0] = 0
        hide = np.zeros(len(t), bool)
        mask = sum(
            1 << i
            for i, n in enumerate(s["tables"]["Attributes"])
            if n in ("atr_hij", "atr_ude", "atr_hiz", "atr_sne", "atr_asi")
        )
        for b in s["tables"].get("SubMeshes", [])[m["subMeshStart"] : m["subMeshStart"] + m["subMeshCount"]]:
            i = (b["IndexOffset"] - m["startIndex"]) // 3
            if b["AttributeMask"] & mask:
                hide[i : i + b["IndexCount"] // 3] = True
        yield SimpleNamespace(
            hide=hide,
            x=x,
            t=t,
            n=col(3)[:, :3].astype(float),
            uv=col(4)[:, :2].astype(float),
            w=w,
            idx=idx,
            palette=m["palette"],
            skin="b0001" in m["material"],
            id=m["id"],
        )


def norm(a):
    return np.linalg.norm(a, axis=-1)
