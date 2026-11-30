"""Exact coincidences of identical hexagonal or square layers, by integer norms.

The points of a hexagonal lattice are Eisenstein integers p + qω and those of a square
lattice Gaussian integers p + qi (in units of the lattice constant); their squared lengths
are the integer *norms* p² ± pq + q² (hexagonal) and p² + q² (square). Every block built
from such layers — rigid, same layer — has a cell whose vectors are such integers too, in
the frame of its bottom layer. A rotation maps an upper-block point onto a lower-block
point only if both have the same norm, so instead of solving for every lattice point at
every twist (:func:`MLM.fastscan.scan_points`: points x twists), :func:`scan_points_exact`

1. computes the norms of the lower points (exact integers),
2. lists the upper points with one of those norms (within the same radius),
3. pairs equal norms and reads the rotation off each pair,

and keeps the pairs whose rotation is one of the angles searched (the exact twists of
:mod:`MLM.commensurate`). It returns the rows :func:`~MLM.fastscan.scan_points` returns
for those angles — same matches, in the same order, with the same per-angle cap — so the
rest of the search (filters, de-duplication, records and their ids) is unchanged. It is
the literature's closed form (Lopes dos Santos et al. 2007, Shallcross et al. 2008; the
coincidence lattice of rotated Eisenstein/Gaussian lattices) applied to whole blocks.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Optional

import numpy as np

from MLM import fastscan

#: Rotation (deg) of a norm-matched pair and an angle searched closer than this are the same
#: angle (exact twists are given to 9 decimals; a pair's rotation is exact to ~1e-12°).
ANGLE_TOL = 1e-7

#: Cell vectors (Å) closer to an integer combination of the root lattice than this are one.
INTEGER_TOL = 1e-6


@dataclass(frozen=True)
class RootLattice:
    """A hexagonal or square primitive lattice (rows a1, a2) and its integer norm form
    N(p, q) = p² + cross·pq + q² (= |p·a1 + q·a2|² / |a1|²)."""

    basis: tuple[tuple[float, float], tuple[float, float]]
    cross: int  # +1 (60° hexagonal), -1 (120° hexagonal), 0 (square)

    def norms(self, coordinates: np.ndarray) -> np.ndarray:
        """Integer norms of root coordinates (P x 2 integers)."""
        p, q = coordinates[:, 0], coordinates[:, 1]
        return p * p + self.cross * p * q + q * q


def root_lattice(in_plane: np.ndarray) -> Optional[RootLattice]:
    """The :class:`RootLattice` of a primitive cell (rows a1, a2), or None if it is neither
    hexagonal (|a1| = |a2|, 60° or 120°) nor square."""
    a1, a2 = (np.asarray(row, dtype=float) for row in in_plane)
    length1, length2 = float(np.linalg.norm(a1)), float(np.linalg.norm(a2))
    if not np.isclose(length1, length2, rtol=1e-9):
        return None
    cosine = float(a1 @ a2) / (length1 * length2)
    for value, cross in ((0.5, 1), (-0.5, -1), (0.0, 0)):
        if abs(cosine - value) < 1e-9:
            return RootLattice((tuple(a1.tolist()), tuple(a2.tolist())), cross)
    return None


def integer_coordinates(lattice_vectors: np.ndarray, root: RootLattice) -> Optional[np.ndarray]:
    """K (2x2 integers) with ``lattice_vectors = K @ root.basis``, or None if there is none."""
    coordinates = np.asarray(lattice_vectors, dtype=float) @ np.linalg.inv(np.array(root.basis))
    rounded = np.round(coordinates)
    if np.abs(coordinates - rounded).max() > INTEGER_TOL * max(1.0, float(np.abs(coordinates).max())):
        return None
    return rounded.astype(np.int64)


@lru_cache(maxsize=64)
def _upper_points(G_bytes: bytes, K_bytes: bytes, cross: int, radius: float) -> tuple[np.ndarray, np.ndarray,
                                                                                         np.ndarray]:
    """Upper lattice points (coefficients m, 2 x Q) within ``radius``, their norms and their
    Cartesian vectors, sorted by norm. Cached (radii in steps of 25 %, see
    :func:`scan_points_exact`): in round 3 every search has the same upper block."""
    G = np.frombuffer(G_bytes).reshape(2, 2)
    K = np.frombuffer(K_bytes, dtype=np.int64).reshape(2, 2)
    inverse = np.linalg.inv(G)
    limits = np.ceil(np.linalg.norm(inverse, axis=1) * radius).astype(int) + 1  # |m_i| <= |row i of G^-1|·R
    m1, m2 = np.meshgrid(np.arange(-limits[0], limits[0] + 1), np.arange(-limits[1], limits[1] + 1), indexing="ij")
    m = np.vstack([m1.ravel(), m2.ravel()]).astype(np.int64)
    vectors = G @ m
    inside = (np.einsum("ij,ij->j", vectors, vectors) <= radius * radius) & np.any(m != 0, axis=0)
    m, vectors = m[:, inside], vectors[:, inside]
    norms = RootLattice(((1.0, 0.0), (0.0, 1.0)), cross).norms(m.T @ K)
    order = np.argsort(norms, kind="stable")
    return m[:, order], norms[order], vectors[:, order]


def scan_points_exact(A: np.ndarray, G: np.ndarray, KA: np.ndarray, KG: np.ndarray, root: RootLattice,
                      angles: fastscan.Angles, tol: float, points: np.ndarray,
                      max_per_angle: Optional[int] = 25) -> list[dict[str, Any]]:
    """:func:`MLM.fastscan.scan_points` (rigid, ``relative_tol = 0``) for two blocks of the
    same hexagonal or square layer, by integer norms.

    ``A``, ``G``: 2x2 matrices whose *columns* are the lower and upper cell vectors (as for
    ``scan_points``); ``KA``, ``KG``: their integer coordinates (:func:`integer_coordinates`,
    rows = cell vectors) in ``root``. Only exact coincidences are found; ``angles`` must be
    exact commensurate twists (shifted), where the scanner finds exactly those.
    """
    all_angles = np.asarray(angles, dtype=float)
    rows: list[dict[str, Any]] = []
    if points.shape[1] == 0 or len(all_angles) == 0:
        return rows
    lower_vectors = A @ points
    lower_norms = root.norms(points.T @ KA)
    radius = float(np.sqrt(np.einsum("ij,ij->j", lower_vectors, lower_vectors).max())) * (1 + 1e-9) + 1e-9
    bucket = float(1.25 ** np.ceil(np.log(radius) / np.log(1.25)))  # >= radius; few distinct values to cache
    upper_m, upper_norms, upper_vectors = _upper_points(np.ascontiguousarray(G, dtype=float).tobytes(),
                                                        np.ascontiguousarray(KG, dtype=np.int64).tobytes(),
                                                        root.cross, bucket)
    within = np.searchsorted(upper_norms, lower_norms.max(), side="right")  # norm <= the largest lower one
    upper_m, upper_norms, upper_vectors = upper_m[:, :within], upper_norms[:within], upper_vectors[:, :within]
    # Pairs (lower j, upper k) with equal norms.
    starts = np.searchsorted(upper_norms, lower_norms, side="left")
    stops = np.searchsorted(upper_norms, lower_norms, side="right")
    counts = stops - starts
    if counts.sum() == 0:
        return rows
    lower_index = np.repeat(np.arange(points.shape[1]), counts)
    first_of_pair = np.repeat(np.cumsum(counts) - counts, counts)  # where each lower point's pairs begin
    upper_index = np.repeat(starts, counts) + (np.arange(len(lower_index)) - first_of_pair)
    # The rotation of each pair, and the searched angle it is (if any).
    rotation = np.degrees(np.arctan2(lower_vectors[1, lower_index], lower_vectors[0, lower_index])
                          - np.arctan2(upper_vectors[1, upper_index], upper_vectors[0, upper_index])) % 360.0
    wrapped = all_angles % 360.0
    order = np.argsort(wrapped, kind="stable")
    sorted_angles = wrapped[order]
    position = np.clip(np.searchsorted(sorted_angles, rotation), 1, len(sorted_angles)) - 1
    candidates = np.stack([position, np.minimum(position + 1, len(sorted_angles) - 1)])
    distance = np.abs(sorted_angles[candidates] - rotation[None, :])
    distance = np.minimum(distance, 360.0 - distance)  # across 0°/360°
    best = candidates[np.argmin(distance, axis=0), np.arange(len(rotation))]
    matched = distance.min(axis=0) < ANGLE_TOL
    angle_index, columns = order[best[matched]], lower_index[matched]
    if len(angle_index) == 0:
        return rows
    by_angle = np.lexsort((columns, angle_index))  # angle (order of ``angles``), then lattice_points order
    angle_index, columns = angle_index[by_angle], columns[by_angle]
    firsts = np.flatnonzero(np.r_[True, angle_index[1:] != angle_index[:-1]])
    # Rows exactly as scan_points builds them, angle by angle.
    G_inverse = np.linalg.inv(G)
    for first, last in zip(firsts, np.r_[firsts[1:], len(angle_index)]):
        cols = np.unique(columns[first:last])
        angle = all_angles[angle_index[first]]
        rotation_matrix = fastscan._rotation_stack(np.array([angle]))[0]
        B = rotation_matrix @ G
        subset = points[:, cols]
        solution = (G_inverse @ rotation_matrix.T) @ (A @ subset)
        rounded = np.round(solution)
        fraction = solution - rounded
        keep = np.nonzero((np.abs(fraction[0]) < tol) & (np.abs(fraction[1]) < tol))[0]
        if len(keep):
            rows.extend(fastscan._rows_for_angle(angle, A, B, subset, solution, rounded, fraction, keep,
                                                 max_per_angle))
    return rows
