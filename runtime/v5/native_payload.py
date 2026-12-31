import json
import struct
import numpy as np

MAGIC = b"AF5DRAW1"

FACE = struct.Struct("<4i")

CORNER = struct.Struct("<5i17d")

FIELDS = {
    "group",
    "nativeFace",
    "afFace",
    "armWeights",
    "fittingSkin",
    "bary",
    "positionMm",
    "normal",
    "uv",
    "afBary",
    "sourcePositionMm",
    "sourceBodyAnchorMm",
}

STRIDE = FACE.size + 3 * CORNER.size

POINT = np.dtype(
    [(name, "<i4") for name in ("group", "face", "af", "skin", "binding")]
    + [
        (name, "<f8", size)
        for name, size in (("bary", 3), ("x", 3), ("normal", 3), ("uv", 2), ("body", 3), ("anchor", 3))
    ]
)

TRIANGLE = np.dtype([(name, "<i4") for name in ("id", "sub", "shaped", "band")] + [("v", POINT, 3)])


class Buffer:
    def __init__(self, base, sub, shaped, band=-1):
        self.data = np.zeros(len(sub), dtype=TRIANGLE)
        self.data["id"] = np.arange(len(sub)) + base
        self.data["sub"] = sub
        self.data["shaped"] = shaped
        self.data["band"] = band
        self.data["v"]["binding"] = -1
        self.bindings = []

    def __len__(self):
        return len(self.data)


def skin(groups, addresses, placed, x, norm, uv, parent, bc, anchor, fixed, sub, shaped, bands):
    rows = Buffer(0, sub, shaped, bands)
    v = rows.data["v"]
    v["group"] = groups
    v["face"] = addresses
    v["af"] = parent[:, None]
    v["skin"] = 1
    v["bary"] = placed
    v["x"] = x
    v["normal"] = norm
    v["uv"] = uv
    v["body"] = bc
    v["anchor"] = anchor
    if fixed:
        # Consult a sewn position once even when many UV corners use it.
        _, first, inv = np.unique(groups, return_index=True, return_inverse=True)
        positions = x.reshape(-1, 3)[first].round(6)
        entries = [fixed.get(tuple(p)) for p in positions]
        selected = np.array([bool(a) for a in entries])[inv.reshape(groups.shape)]
        rows.bindings = [entries[i] for i in inv.reshape(groups.shape)[selected]]
        v["binding"][selected] = np.arange(len(rows.bindings))
    return rows


def clothing(base, sub, shaped, addr, t, bc, x, norm, uv, orig):
    rows = Buffer(base, sub, shaped)
    v = rows.data["v"]
    v["group"] = t
    v["face"] = addr
    # On the same face and group the first corner owns the source address.
    key = (addr.astype(np.int64) << 32) | t.astype(np.int64)
    _, i, j = np.unique(key, return_index=True, return_inverse=True)
    first = i[j.reshape(t.shape)]
    v["bary"] = bc.reshape(-1, 3)[first]
    v["anchor"] = orig.reshape(-1, 3)[first]
    v["x"] = x[t]
    v["normal"] = norm[t]
    v["uv"] = uv[t]
    v["body"][:, :, 0] = 1.0
    return rows


def bands(rows):
    return rows.data["band"] if isinstance(rows, Buffer) else [r["band"] for r in rows if "band" in r]


def write(request, packet):
    attachments = []
    draws = packet["meshes"]
    blank = [dict(d, faces=[]) for d in draws]
    counts = [len(d["faces"]) for d in draws]
    buffers = []
    face = FACE.pack_into
    corner = CORNER.pack_into
    for d in draws:
        rows = d["faces"]
        if isinstance(rows, Buffer):
            # A visibility split may still have emitted traditional rows.
            # Keep one consecutive attachment index across all draws.
            data = rows.data
            if rows.bindings and attachments:
                data = data.copy()
                ids = data["v"]["binding"]
                ids[ids >= 0] += len(attachments)
            attachments.extend(rows.bindings)
            buffers.append(memoryview(data).cast("B"))
            continue
        core = bytearray(len(rows) * STRIDE)
        offset = 0
        for f in d["faces"]:
            tri = f["corners"]
            if len(tri) != 3 or len(f) > 4 + int("band" in f):
                raise ValueError("Unknown triangle layout")
            face(core, offset, f["id"], f["submesh"], int(f["shaped"]), f.get("band", -1))
            offset += FACE.size
            for v in tri:
                if not FIELDS.issuperset(v) or v["sourcePositionMm"] != v["sourceBodyAnchorMm"]:
                    raise ValueError("Unknown V5 vertex layout")
                arm = v.get("armWeights")
                slot = -1
                if arm is not None:
                    slot = len(attachments)
                    attachments.append(arm)
                corner(
                    core,
                    offset,
                    v["group"],
                    v["nativeFace"],
                    v["afFace"],
                    int(v.get("fittingSkin", False)),
                    slot,
                    *v["bary"],
                    *v["positionMm"],
                    *v["normal"],
                    *v["uv"],
                    *v["afBary"],
                    *v["sourcePositionMm"],
                )
                offset += CORNER.size
        if offset != len(core):
            raise ValueError("Draw length")
        buffers.append(core)
    header = json.dumps(
        dict(job=dict(packet, meshes=blank), counts=counts, attachments=attachments),
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    with request.open("xb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<i", len(header)))
        f.write(header)
        for block in buffers:
            f.write(block)
