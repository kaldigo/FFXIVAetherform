"""Retain source skin-to-cloth gaps during V4 normal integration."""
import numpy as np
from scipy.sparse import coo_matrix

from garment_contact_contours import filter_witnesses
from reconstruction_layers import gaps, scaffold_clearance, witnesses


class SourceClearance:
    def __init__(self, flat, skin_faces, policy):
        self.flat = flat
        self.skin_faces = skin_faces
        self.policy = policy
        self.witnesses = None

    def rows(self, positions, triangles, directions, free):
        skin = np.zeros(len(triangles), dtype=bool)
        skin[self.skin_faces] = True
        self.witnesses = witnesses(self.flat, triangles, skin, 8.)
        effective, _ = filter_witnesses(self.witnesses, triangles, self.policy)
        effective, _ = scaffold_clearance(effective, positions, triangles, 1.e-4)
        required = effective["sourceGapMm"] - gaps(positions, triangles, effective)
        vertices = np.c_[triangles[effective["clothFace"]], triangles[effective["skinFace"]]]
        barycentric = np.c_[effective["clothBary"], -effective["skinBary"]]
        coefficients = barycentric * np.einsum("vij,vj->vi", directions[vertices], effective["normal"])
        coefficients *= free[vertices]
        indices = np.repeat(np.arange(len(vertices)), vertices.shape[1])
        operator = coo_matrix((coefficients.ravel(), (indices, vertices.ravel())),
                              shape=(len(vertices), len(positions))).tocsr()
        operator.eliminate_zeros()
        movable = np.diff(operator.indptr) > 0
        return operator[movable], required[movable]
