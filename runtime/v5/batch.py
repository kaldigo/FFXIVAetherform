import time
import json


def write(p, x):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, indent=2, allow_nan=False), encoding="utf8")
    # On Windows a simultaneous status reader can briefly deny an atomic
    # rename. Retain the previous complete file while the reader finishes.
    for attempt in range(16):
        try:
            tmp.replace(p)
            return
        except PermissionError:
            if attempt == 15:
                raise
            time.sleep(min(0.25, 0.01 * 2**attempt))
