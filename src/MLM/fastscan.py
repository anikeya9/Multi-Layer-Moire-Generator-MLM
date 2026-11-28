"""A vectorised re-implementation of ``match.run`` / ``match.run_and_filter``.

``match.scan`` loops over every lattice point in Python, once per angle. Here the
lattice points of a whole block of angles are solved in one NumPy call, which gives
the same matches many times faster. ``match.py`` itself is unchanged and stays the
reference: with the default options :func:`run` returns *the same DataFrame* as
``match.run`` (same rows, order and values; checked in ``tests/test_fastscan.py``),
and :func:`run_and_filter` reuses ``match.filtermatches`` unchanged.

Two options lift limits of ``match.scan`` (both off by default, i.e. identical results):

- ``include_axes=True``: also try lattice points with a zero coefficient, ``n = (k, 0)``
  and ``(0, k)``. ``match.scan`` skips them, so e.g. the lower block's own cell can never
  be found in round 2.
- ``max_per_angle``: ``match.scan`` keeps only the 25 shortest matches per angle; pass a
  larger number (or ``None`` for all) to keep more.

:func:`scan_points` can also use the closed-form inverse ``B⁻¹ = G⁻¹·R(−θ)`` instead of
``np.linalg.solve`` (``inverse=True``, what the searches use): a few times faster, the same
matches, and values that differ from ``match.scan`` only in the last bits (~1e-16).

>>> from MLM.io import read_vasp
>>> lattice, _, _ = read_vasp("moire_structures/bto/bto_1-layer.vasp")
>>> a1, a2 = lattice["a"][:2], lattice["b"][:2]
>>> table = run(a1, a2, a1, a2, 22.0, 23.0, 0.01, 5e-4, -10, 10)
>>> sorted(set(round(x, 2) for x in table["angle"]))
[22.62]
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Union

import numpy as np
import polars as pl

from MLM.match import filtermatches

#: Angles solved per NumPy call (at most); bounds memory to ~ chunk x 2 x (lattice points) floats.
ANGLE_CHUNK = 256

#: Angles in degrees: a list or a 1-D array.
Angles = Union[Sequence[float], np.ndarray]

#: Upper bound on (angles x lattice points) per NumPy call, so that large boxes use
#: smaller angle chunks (~100 MB of temporaries) instead of ``ANGLE_CHUNK`` x P.
CHUNK_ELEMENTS = 2_000_000


def lattice_points(nmin: int, nmax: int, include_axes: bool = False) -> np.ndarray:
    """2 x P integer coefficients in ``match.scan``'s order (x outer, y inner).

    ``match.scan`` uses ``range(nmin, nmax)`` (``nmax`` excluded) and skips every point
    with a zero coefficient; ``include_axes=True`` only skips the origin.

    >>> lattice_points(-1, 2).tolist()
    [[-1, -1, 1, 1], [-1, 1, -1, 1]]
    """
    axis = np.arange(nmin, nmax, dtype=np.int64)
    grid_x, grid_y = np.meshgrid(axis, axis, indexing="ij")  # x outer, y inner, like the loops of match.scan
    x, y = grid_x.ravel(), grid_y.ravel()
    keep = (x != 0) | (y != 0) if include_axes else (x != 0) & (y != 0)
    return np.vstack([x[keep], y[keep]]).reshape(2, -1)


def shell_points(box: tuple[int, int], inner: Optional[tuple[int, int]] = None,
                 include_axes: bool = False) -> np.ndarray:
    """Points of the box ``range(*box)``² that are not in ``range(*inner)``² (2 x P).

    Used to grow a search in shells: scanning ``box`` = (-20, 20) with ``inner`` = (-10, 10)
    after the box (-10, 10) covers (-20, 20) exactly once.

    >>> shell_points((-2, 2), (-1, 1)).shape[1], lattice_points(-2, 2).shape[1]
    (8, 9)
    """
    points = lattice_points(box[0], box[1], include_axes)
    if inner is None:
        return points
    inside = np.all((points >= inner[0]) & (points < inner[1]), axis=0)
    return points[:, ~inside]


def sort_key(row: dict[str, Any]) -> tuple[int, int, int]:
    """Order of the matches of one angle: by |n| (exact, integer), then n1, n2.

    This is the order of ``match.scan`` (sorted by |n|, stable over its x-outer/y-inner
    loop), so capping a union of shells with it gives the same matches as one big box.
    """
    n1, n2 = int(row["n1"]), int(row["n2"])
    return n1 * n1 + n2 * n2, n1, n2


def cap_per_angle(rows: list[dict[str, Any]], cap: Optional[int]) -> list[dict[str, Any]]:
    """The ``cap`` first matches (:func:`sort_key`) of every angle, angles in increasing order."""
    by_angle: dict[float, list[dict[str, Any]]] = {}
    for row in rows:
        by_angle.setdefault(row["angle"], []).append(row)
    out: list[dict[str, Any]] = []
    for angle in sorted(by_angle):
        matches = sorted(by_angle[angle], key=sort_key)
        out.extend(matches if cap is None else matches[:cap])
    return out


def _rotation_stack(angles_deg: np.ndarray) -> np.ndarray:
    """(T, 2, 2) anticlockwise rotations, built exactly as in ``match.scan``."""
    theta = np.deg2rad(angles_deg)
    cos, sin = np.cos(theta), np.sin(theta)
    rotations = np.empty((len(angles_deg), 2, 2), dtype=np.float64)
    rotations[:, 0, 0], rotations[:, 0, 1] = cos, -sin
    rotations[:, 1, 0], rotations[:, 1, 1] = sin, cos
    return rotations


def scan_angles(
    A: np.ndarray,
    G: np.ndarray,
    angles: Angles,
    tol: float,
    nmin: int,
    nmax: int,
    include_axes: bool = False,
    max_per_angle: Optional[int] = 25,
    relative_tol: float = 0.0,
) -> list[dict[str, Any]]:
    """All matches for every angle in ``angles`` (rows like ``match.scan`` + ``"angle"``).

    ``A``, ``G``: 2x2 matrices whose *columns* are the lower and upper lattice vectors.
    A point matches if both fractional errors are below ``tol + relative_tol · |m|``
    (``relative_tol = 0``: exactly ``match.scan``'s criterion). A strain ε moves the
    upper coordinates by about ε·|m|, so strained searches use ``relative_tol ≈ ε``.
    """
    return scan_points(A, G, angles, tol, lattice_points(nmin, nmax, include_axes), max_per_angle, relative_tol)


def scan_points(
    A: np.ndarray,
    G: np.ndarray,
    angles: Angles,
    tol: float,
    points: np.ndarray,
    max_per_angle: Optional[int] = 25,
    relative_tol: float = 0.0,
    inverse: bool = False,
) -> list[dict[str, Any]]:
    """:func:`scan_angles` for a given set of lower lattice points (2 x P integers).

    The points must be in :func:`lattice_points` order (any subset of it, e.g. a shell)
    for the per-angle cap to pick the same matches as ``match.scan`` would.

    ``inverse=True``: coordinates from ``G⁻¹·R(−θ)·(A·n)`` (two 2x2 products per angle)
    instead of ``np.linalg.solve(R(θ)·G, A·n)``. Same matches; ``err_*`` and ``m*_true``
    differ from ``match.scan`` by ~1e-16 (``delvec`` uses the rounded ``m`` either way).
    """
    all_angles = np.asarray(angles, dtype=float)
    rows: list[dict[str, Any]] = []
    if points.shape[1] == 0 or len(all_angles) == 0:
        return rows
    lower_points = A @ points  # all lower lattice points, Cartesian (2 x P)
    chunk_size = max(1, min(ANGLE_CHUNK, CHUNK_ELEMENTS // points.shape[1]))
    G_inverse = np.linalg.inv(G) if inverse else None
    for start in range(0, len(all_angles), chunk_size):
        chunk = all_angles[start:start + chunk_size]
        rotations = _rotation_stack(chunk)
        B = rotations @ G  # rotated upper lattice for every angle (T, 2, 2)
        if G_inverse is not None:
            # B⁻¹ = G⁻¹·R(θ)ᵀ (a rotation's inverse is its transpose)
            solution = (G_inverse @ rotations.transpose(0, 2, 1)) @ lower_points
        else:
            targets = np.broadcast_to(lower_points, (len(chunk),) + lower_points.shape)
            solution = np.linalg.solve(B, targets)  # coordinates in the rotated upper basis
        rounded = np.round(solution)
        fraction = solution - rounded
        limit = tol if not relative_tol else tol + relative_tol * np.linalg.norm(solution, axis=1)
        is_match = (np.abs(fraction[:, 0, :]) < limit) & (np.abs(fraction[:, 1, :]) < limit)
        for t in np.nonzero(is_match.any(axis=1))[0]:
            rows.extend(_rows_for_angle(chunk[t], A, B[t], points, solution[t], rounded[t], fraction[t],
                                        np.nonzero(is_match[t])[0], max_per_angle))
    return rows


def _rows_for_angle(angle, A, B, points, solution, rounded, fraction, columns, max_per_angle):
    """Build the match dicts of one angle exactly like ``match.scan`` does."""
    matches = []
    for j in columns:
        n1, n2 = points[:, j]
        m1, m2 = rounded[:, j]
        matchpoint = A @ np.array([n1, n2])
        delvec = np.linalg.norm(B @ np.array([m1, m2]) - matchpoint)
        matches.append({
            "n1": n1, "n2": n2, "m1": int(m1), "m2": int(m2),
            "norm_m1m2": np.linalg.norm([m1, m2]),
            "err_m1": fraction[0, j], "err_m2": fraction[1, j],
            "delvec": delvec,
            "m1_true": solution[0, j], "m2_true": solution[1, j],
            "matchpoint": matchpoint.tolist(),
        })
    matches = sorted(matches, key=lambda x: np.linalg.norm([x["n1"], x["n2"]]))
    if max_per_angle is not None:
        matches = matches[:max_per_angle]
    for match in matches:
        match["angle"] = angle
    return matches


#: Python types of the columns, as ``polars.DataFrame.row(named=True)`` returns them.
_INT_COLUMNS = ("n1", "n2", "m1", "m2")


def _as_python(row: dict[str, Any]) -> dict[str, Any]:
    """A scan row with the value types a polars round trip gives (int, float, list)."""
    out: dict[str, Any] = {}
    for key, value in row.items():
        if key in _INT_COLUMNS:
            out[key] = int(value)
        elif key == "matchpoint":
            out[key] = [float(x) for x in value]
        else:
            out[key] = float(value)
    return out


def filter_rows(a1, a2, rows: list[dict[str, Any]], goodangle: float = 90.0) -> list[list[dict[str, Any]]]:
    """``match.filtermatches(a1, a2, pl.DataFrame(rows), goodangle)`` without the DataFrame.

    Same pairs, same order, same values (the angle test is the same NumPy arithmetic);
    building a DataFrame, filtering it per angle and reading rows back took most of the
    time of a search with a large lower cell. Angles are visited in order of first
    appearance; ``rows`` from :func:`scan_points` are sorted by angle.
    """
    A = np.array([a1, a2]).T
    cos = np.cos(np.deg2rad(goodangle))
    by_angle: dict[float, list[dict[str, Any]]] = {}
    for row in rows:
        by_angle.setdefault(row["angle"], []).append(row)
    results: list[list[dict[str, Any]]] = []
    for group in by_angle.values():
        N = np.array([[row["n1"], row["n2"]] for row in group], dtype=np.int64)
        V = N @ A.T
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        dot = V @ V.T
        ix, iy = np.where(np.isclose(dot, cos, rtol=1e-3))
        if len(ix) == 0:
            continue
        named = [_as_python(row) for row in group]
        for a, b in zip(ix, iy):
            delta = np.rad2deg(np.acos(dot[a, b])) - goodangle
            results.append([named[a], named[b], {"delgoodangle": delta}])
    return results


def run(a1, a2, g1, g2, degmin, degmax, degstep, dtol, nmin, nmax,
        include_axes: bool = False, max_per_angle: Optional[int] = 25, relative_tol: float = 0.0) -> pl.DataFrame:
    """Drop-in for ``match.run`` (same arguments, same DataFrame), plus the options."""
    A = np.array([a1, a2]).T
    G = np.array([g1, g2]).T
    angles = np.arange(degmin, degmax, degstep)
    angles = angles[angles != 0]  # match.run skips exactly 0
    return pl.DataFrame(scan_angles(A, G, angles, dtol, nmin, nmax, include_axes, max_per_angle, relative_tol))


def run_and_filter(a1, a2, g1, g2, degmin, degmax, degstep, dtol, nmin, nmax, goodangles,
                   include_axes: bool = False, max_per_angle: Optional[int] = 25,
                   relative_tol: float = 0.0) -> list[dict[str, Any]]:
    """Drop-in for ``match.run_and_filter``; the filtering is ``match.filtermatches`` itself."""
    df = run(a1, a2, g1, g2, degmin, degmax, degstep, dtol, nmin, nmax, include_axes, max_per_angle, relative_tol)
    if df.height == 0:
        return []
    return [{"goodangle": good_angle, "results": filtermatches(a1, a2, df, good_angle)}
            for good_angle in goodangles]
