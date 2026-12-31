from importlib.util import module_from_spec
import numpy as np


def bind(source):
    import garment_zones as reference

    kernel = module_from_spec(reference.__spec__)
    kernel.__spec__.loader.exec_module(kernel)
    compute = kernel.probe_zone
    partition = kernel.merge_compatible
    proposals = kernel.propose_partitions
    cache = {}
    frame = None

    def subsets(src, surface, faces, *args):
        nonlocal frame
        here = np.zeros(len(src.triangles), bool)
        here[faces] = True
        pairs = surface["pairs"]
        mask = here[pairs[:, 0]] | here[pairs[:, 1]]
        frame = dict(
            surface,
            pairs=pairs[mask],
            edges=surface["edges"][mask],
            free=[e for e in surface["free"] if here[e["face"]]],
        )
        yield from proposals(src, surface, faces, *args)
        frame = None

    def solve(src, surface, *args):
        if frame is None:
            raise RuntimeError("No active sheet")
        return partition(src, frame, *args)

    def probe(src, surface, faces, support, model, up):
        key = (faces.tobytes(), model, support["vertices"].tobytes())
        if key not in cache:
            cache[key] = compute(src, surface, faces, support, model, up)
        return cache[key]

    kernel.propose_partitions = subsets
    kernel.merge_compatible = solve
    kernel.probe_zone = probe
    return kernel.analyze


def analyze(source, *args, **kw):
    return bind(source)(source, *args, **kw)
