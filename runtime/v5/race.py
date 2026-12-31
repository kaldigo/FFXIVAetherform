import numpy as np
from body_inputs import asset

# RuntimeRefitService normalizes the source once and applies the race
# deformation to the finished model, after native serialization.
identity = True
with np.load(asset("bank")) as b:
    pbd = {k: np.eye(4) for k in b["rigNames"]}


def racepos(p, w, names):
    return p
