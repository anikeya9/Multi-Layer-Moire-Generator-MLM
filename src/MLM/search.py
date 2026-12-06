"""Pairwise and hierarchical (tournament-tree) moiré search.

This module *wraps* ``MLM.match`` — it never changes it. The building block is

    search_pair(lower, upper, params, filters) -> list[MoireStructure]

which sweeps the twist of ``upper`` relative to ``lower`` with
``match.run_and_filter`` and turns every commensurate cell it finds into a new
:class:`~MLM.structure.MoireStructure` with ``parents = [lower.id, upper.id]``.

``build_stack`` (further down) only orchestrates repeated calls of the same
function over the pairing plan produced by :func:`plan_rounds`.

Layout of this file
-------------------
1. ``SearchParams`` / ``Filters``   – what to search and what to keep
2. raw matches → candidate cells    – conversion + de-duplication
3. ``find_candidates`` / ``search_pair``
4. pairing planner                  – pure functions, no I/O
5. ``build_stack``                  – the tree driver (writes YAMLs + index)
"""

from __future__ import annotations

import math
import multiprocessing
import os
import pickle
import tempfile
import time
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
import yaml

from MLM import exact_scan, fastscan
from MLM.index import SPEC_FILENAME, RecordList, RunStore, get_many, prepare_row
from MLM.match import run_and_filter
from MLM.runinfo import RunInfo
from MLM.stack_symmetry import SYMMETRY_MODES, StackSymmetry
from MLM.strain import STRAIN_MODES, Elastic, fit_strain, scan_tolerance, strain_energy, strain_magnitude
from MLM.structure import MoireStructure, PathLike, read_primitive

# ===========================================================================
# 1. Parameters and filters
# ===========================================================================

#: Allowed values of ``SearchParams.merge_equivalent_twists``.
MERGE_MODES = ("none", "rotation", "rotation+mirror")

#: Per-angle match cap used by ``max_matches_per_angle="auto"`` in strained searches.
STRAINED_MATCHES_PER_ANGLE = 200

#: Allowed values of ``SearchParams.scanner``.
SCANNERS = ("fast", "match")

#: ``SearchParams`` fields added after the stack-spec format was fixed; left out of
#: saved specs while unset (``None``), so older runs still resume.
OPTIONAL_PARAMS = ("n_step", "n_limit", "max_cell_area", "twists", "algebraic", "refine")


@dataclass(frozen=True)
class SearchParams:
    """Parameters of one pairwise search (one call of ``match.run_and_filter``).

    The first seven fields are passed straight to ``run_and_filter``:

    - ``degmin``, ``degmax``, ``degstep`` — twist sweep in degrees (``degmax`` excluded,
      as in ``np.arange``). The twist is the rotation of the upper block's bottom layer
      relative to the lower block's **top** layer (the layer directly below it); see
      :meth:`window_for` for how this becomes the absolute angle ``match.run`` sweeps.
    - ``dtol`` — tolerance on the *fractional* coordinates of a match (``match.scan``'s
      ``tol``); the Å residual of each match is reported separately as ``delvec``.
    - ``nmin``, ``nmax`` — range of integer coefficients searched on the lower lattice.
    - ``goodangles`` — target angles (deg) between the two moiré vectors.

    The remaining fields control how the raw matches are post-processed here:

    - ``dedupe`` — merge matches that describe the same cell (see :func:`deduplicate`).
    - ``keep_supercells`` — keep non-minimal cells (integer multiples) found at the
      same twist. ``False`` keeps only the smallest cell, like the notebooks did.
    - ``angle_cluster_tol`` — matches with the same lattice at twists closer than this
      (deg) are the same structure seen at neighbouring grid angles; only the
      lowest-residual one is kept. ``None`` → ``1.5 * degstep``.
    - ``strain_mode`` — which strain tensors are allowed when a layer has a strain limit
      (see :mod:`MLM.strain`): ``"isotropic"`` (default; ε = e·I), ``"axial"``
      (ε = diag(e_xx, e_yy)) or ``"full"`` (any symmetric ε). Ignored without strain.
    - ``scanner`` — ``"fast"`` (default): :mod:`MLM.fastscan`, a vectorised version of
      ``match.run`` that returns identical matches 10–70× faster; ``"match"``: call
      ``match.run_and_filter`` itself (the reference implementation).
    - ``include_axes`` — also try lattice points with a zero coefficient (``n = (k, 0)``),
      which ``match.scan`` skips (``"fast"`` scanner only).
    - ``max_matches_per_angle`` — ``"auto"`` (default): 25 like ``match.scan`` for rigid
      searches, :data:`STRAINED_MATCHES_PER_ANGLE` (200) for strained ones; or an integer,
      or ``None`` for unlimited (``"fast"`` scanner only). With strain ε *any* cell larger
      than about a/ε can be matched, so the list per angle grows without bound with the n
      range; 25 would crowd out the longer, less strained cells, unlimited explodes in
      later rounds (PTO/STO/PTO round 2: 1.5 s with 200, ~2 min unlimited). In round 1,
      200 finds every cell at 1 %/1 % limits and ~80 % at 2 %/2 %.
    - ``merge_equivalent_twists`` — ``"none"`` (default), ``"rotation"`` or
      ``"rotation+mirror"``: treat twists related by the upper layer's lattice symmetry
      as one structure (see :func:`merge_equivalent_twists`).
    - ``strain_residual_tol`` — Å; a strained cell is accepted only if straining closes
      it to within this (the point of straining is a perfect match). Mainly matters for
      ``isotropic``/``axial``, which cannot fix a mismatch in cell *shape*.

    Adaptive range, budget and exact twists (``"fast"`` scanner only; see
    :func:`find_candidates`):

    - ``n_step``, ``n_limit`` — grow the n range per search instead of using one fixed
      box. Start with ``nmin``/``nmax``, then add shells of width ``n_step`` (only the new
      points are scanned) until the stop rule holds, never beyond ``|n| <= n_limit``.
      Without a budget the search stops once the smallest cell is certain (nothing outside
      the scanned box can be smaller); with ``max_cell_area`` the range is sized so that
      every cell within the budget is found. Both must be given together.
    - ``max_cell_area`` — Å²; cells larger than this are not candidates. A bound on the
      final stack is valid in every round, because the final cell is a supercell of every
      block below it (``build_stack(max_atoms=...)`` sets it from an atom budget).
    - ``twists`` — test exactly these twists (deg, relative to the lower block's top
      layer, within ``[degmin, degmax)``) instead of the grid ``degmin:degstep:degmax``;
      e.g. the exact commensurate twists of :mod:`MLM.commensurate`. Use a tight ``dtol``
      (1e-6) with exact twists: true matches are then exact, chance near-matches are not.
    - ``algebraic`` — with exact ``twists``, two rigid blocks of the same hexagonal or square
      layer are searched by integer norms (:mod:`MLM.exact_scan`: the same matches, without
      testing every lattice point at every twist). ``None`` (default): wherever that applies,
      else the numerical scan; ``False``: always the numerical scan; ``True``: required.
    - ``refine`` — on a twist grid, scan a coarse subset of it first and then only the fine
      angles that can match (:func:`MLM.fastscan.scan_points_refined`: the same rows as
      scanning every angle, provably). ``None`` (default): rigid searches on a grid (up to
      ~6x faster; strained searches gain nothing); ``False``: never.

    >>> SearchParams(degmin=22.0, degmax=23.0, nmin=-10, nmax=10, goodangles=(90.0,))
    SearchParams(degmin=22.0, degmax=23.0, degstep=0.01, dtol=0.0005, nmin=-10, nmax=10, ...)
    """

    degmin: float = 1.0
    degmax: float = 45.0
    degstep: float = 0.01
    dtol: float = 5e-4
    nmin: int = -10
    nmax: int = 10
    goodangles: tuple[float, ...] = (90.0,)
    dedupe: bool = True
    keep_supercells: bool = False
    angle_cluster_tol: Optional[float] = None
    strain_mode: str = "isotropic"
    strain_residual_tol: float = 1e-6
    scanner: str = "fast"
    merge_equivalent_twists: str = "none"
    include_axes: bool = False
    max_matches_per_angle: Union[int, None, str] = "auto"
    n_step: Optional[int] = None
    n_limit: Optional[int] = None
    max_cell_area: Optional[float] = None
    twists: Optional[tuple[float, ...]] = None
    algebraic: Optional[bool] = None
    refine: Optional[bool] = None

    def __post_init__(self) -> None:
        # NumPy numbers (e.g. an area computed with np.linalg.det) as plain Python ones: they are
        # written to stack_spec.yaml / progress.yaml, and yaml.safe_dump cannot write NumPy scalars.
        for name in ("degmin", "degmax", "degstep", "dtol", "angle_cluster_tol", "strain_residual_tol",
                     "max_cell_area"):
            value = getattr(self, name)
            if isinstance(value, (np.floating, np.integer)):
                object.__setattr__(self, name, float(value))
        for name in ("nmin", "nmax", "n_step", "n_limit", "max_matches_per_angle"):
            value = getattr(self, name)
            if isinstance(value, np.integer):
                object.__setattr__(self, name, int(value))
        # Accept lists from YAML but store an (immutable, hashable) tuple.
        object.__setattr__(self, "goodangles", tuple(float(a) for a in self.goodangles))
        if self.twists is not None:
            object.__setattr__(self, "twists", tuple(sorted(float(t) for t in self.twists)))
        if (self.n_step is None) != (self.n_limit is None):
            raise ValueError(f"n_step and n_limit go together (grow the n range by n_step up to n_limit), "
                             f"got n_step={self.n_step}, n_limit={self.n_limit}")
        if self.n_step is not None and self.n_limit is not None:
            if not (isinstance(self.n_step, int) and self.n_step > 0):
                raise ValueError(f"n_step must be a positive integer, got {self.n_step!r}")
            if not isinstance(self.n_limit, int) or self.n_limit < max(self.nmax, -self.nmin):
                raise ValueError(f"n_limit must be an integer >= max(nmax, -nmin) = {max(self.nmax, -self.nmin)}, "
                                 f"got {self.n_limit!r}")
        if self.max_cell_area is not None and not self.max_cell_area > 0:
            raise ValueError(f"max_cell_area must be > 0 (Å²), got {self.max_cell_area!r}")
        if self.scanner == "match" and (self.n_step is not None or self.twists is not None):
            raise ValueError("n_step / twists need scanner='fast' (match.run scans one fixed box on a grid)")
        if self.algebraic is not None and not isinstance(self.algebraic, bool):
            raise ValueError(f"algebraic must be None, True or False, got {self.algebraic!r}")
        if self.refine not in (None, False):
            raise ValueError(f"refine must be None (where it pays off) or False, got {self.refine!r}")
        if self.algebraic and self.twists is None:
            raise ValueError("algebraic=True needs exact twists (the integer-norm search finds exact coincidences)")
        if self.degmax <= self.degmin or self.degstep <= 0:
            raise ValueError(f"need degmin < degmax and degstep > 0, got {self.degmin}, {self.degmax}, {self.degstep}")
        if self.merge_equivalent_twists not in MERGE_MODES:
            raise ValueError(f"merge_equivalent_twists must be one of {MERGE_MODES}, "
                             f"got {self.merge_equivalent_twists!r}")
        if self.scanner not in SCANNERS:
            raise ValueError(f"scanner must be one of {SCANNERS}, got {self.scanner!r}")
        if self.max_matches_per_angle is not None and self.max_matches_per_angle != "auto" \
                and not (isinstance(self.max_matches_per_angle, int) and self.max_matches_per_angle > 0):
            raise ValueError(f"max_matches_per_angle must be 'auto', None or a positive integer, "
                             f"got {self.max_matches_per_angle!r}")
        if self.scanner == "match" and (self.include_axes or self.max_matches_per_angle not in ("auto", 25)):
            raise ValueError("include_axes / max_matches_per_angle need scanner='fast' "
                             "(match.scan has them built in: no axes, 25 matches per angle)")
        if self.strain_mode not in STRAIN_MODES:
            raise ValueError(f"strain_mode must be one of {STRAIN_MODES}, got {self.strain_mode!r}")
        if self.nmax <= self.nmin:
            raise ValueError(f"need nmin < nmax, got {self.nmin}, {self.nmax}")

    @property
    def cluster_tol(self) -> float:
        """Effective ``angle_cluster_tol`` in degrees."""
        if self.angle_cluster_tol is None:
            return 1.5 * self.degstep
        return self.angle_cluster_tol

    def window_for(self, lower: MoireStructure) -> tuple[float, float]:
        """The absolute (degmin, degmax) that ``match.run`` sweeps for this ``lower`` block.

        ``match.scan`` rotates the upper lattice relative to the lower block's *frame*
        (its bottom layer). Twists are defined relative to the lower block's *top* layer,
        so the window is shifted by that layer's rotation, :func:`twist_offset`.
        For a monolayer the shift is 0; for a 22.62° bilayer a twist window of
        1–60.01° is swept as 23.62–82.63°, which is the window of
        ``trilayer_candidate_finder.ipynb`` (``degmin = degree + 1``).

        >>> root = MoireStructure.from_poscar("moire_structures/bto/bto_1-layer.vasp", "bto")
        >>> SearchParams(degmin=1.0, degmax=60.01).window_for(root)
        (1.0, 60.01)
        """
        offset = twist_offset(lower)
        return self.degmin + offset, self.degmax + offset

    def twists_in_window(self) -> np.ndarray:
        """The twists tested (deg, relative to the lower block's top layer): the grid
        ``degmin:degstep:degmax``, or the given ``twists`` that lie in ``[degmin, degmax)``.

        >>> SearchParams(degmin=20.0, degmax=40.0, twists=(13.17, 21.79, 38.21)).twists_in_window().tolist()
        [21.79, 38.21]
        """
        if self.twists is None:
            return np.arange(self.degmin, self.degmax, self.degstep)
        return _twists_in(self.twists, self.degmin, self.degmax).copy()

    def angles_for(self, lower: MoireStructure,
                   twist_window: Optional[tuple[float, float]] = None) -> np.ndarray:
        """The absolute angles (deg) the scanner tests for this ``lower`` block.

        :meth:`twists_in_window` shifted by :func:`twist_offset` (see :meth:`window_for`);
        an angle of exactly 0 is skipped, as in ``match.run``. ``twist_window`` = (low, high)
        keeps only the twists in it (the same grid points, fewer of them).
        """
        angles: np.ndarray
        offset = twist_offset(lower)
        if self.twists is None:
            degmin, degmax = self.window_for(lower)
            angles = np.arange(degmin, degmax, self.degstep)  # exactly what match.run / fastscan.run sweep
        else:
            angles = offset + self.twists_in_window()
        if twist_window is not None:
            twists = angles - offset
            angles = angles[(twists >= twist_window[0]) & (twists <= twist_window[1])]
        return angles[angles != 0]

    def estimated_cost(self) -> int:
        """Rough work estimate: number of (angle, lattice point) pairs tested.

        ``match.scan`` tests every lower-lattice point with both coefficients
        non-zero at every angle. Useful to compare rounds before running them.
        With ``n_step`` this is the cost of the first box only.

        >>> SearchParams(degmin=1, degmax=2, degstep=0.01, nmin=-10, nmax=10).estimated_cost()
        36100
        """
        n_angles = len(self.twists_in_window())
        n_side = self.nmax - self.nmin - 1  # range(nmin, nmax) without the 0
        return int(n_angles * n_side * n_side)



@lru_cache(maxsize=64)
def _twists_in(twists: tuple[float, ...], degmin: float, degmax: float) -> np.ndarray:
    """``twists`` in ``[degmin, degmax)`` as an array, once per parameter set (thousands of
    exact twists, filtered for every search, took a quarter of a search's time)."""
    return np.array([t for t in twists if degmin <= t < degmax], dtype=float)


@dataclass(frozen=True)
class Filters:
    """Thresholds deciding which candidates move on to the next round.

    Filters never delete anything: rejected candidates are still written to YAML
    and appear in ``index.csv`` with ``passed_filter = False``.

    - ``max_residual`` — max ``residual`` (Å) of the combination step itself.
    - ``max_cumulative_residual`` — max ``cumulative_residual`` (Å).
    - ``max_layer_residual`` — max of ``layer_residuals`` (Å): the cell's true error
      against every layer. Unlike ``cumulative_residual`` it sees errors that grow when
      an imperfect cell is multiplied up in later rounds (important for heterostructures).
    - ``max_length_mismatch`` — max | |a1| − |a2| | (Å); the notebooks used 0.1 to keep
      cells with equal-length vectors. ``None`` disables it.
    - ``max_strain_energy`` — meV/Å²; only applied where elastic constants are known.

    >>> Filters(max_residual=1e-3).passes(candidate)   # doctest: +SKIP
    True
    """

    max_residual: Optional[float] = None
    max_cumulative_residual: Optional[float] = None
    max_layer_residual: Optional[float] = None
    max_length_mismatch: Optional[float] = None
    max_strain_energy: Optional[float] = None

    def passes(self, record: MoireStructure) -> bool:
        """True if ``record`` satisfies every threshold that is set."""
        return not self.reasons_rejected(record)

    def reasons_rejected(self, record: MoireStructure) -> list[str]:
        """Human-readable list of the thresholds ``record`` violates (empty = passes)."""
        reasons: list[str] = []
        if record.is_root:
            return reasons  # roots have no residual; they always pass
        if self.max_residual is not None and record.residual is not None and record.residual > self.max_residual:
            reasons.append(f"residual {record.residual:.3g} > {self.max_residual:.3g}")
        if (
            self.max_cumulative_residual is not None
            and record.cumulative_residual is not None
            and record.cumulative_residual > self.max_cumulative_residual
        ):
            reasons.append(
                f"cumulative_residual {record.cumulative_residual:.3g} > {self.max_cumulative_residual:.3g}"
            )
        worst = record.worst_layer_residual
        if self.max_layer_residual is not None and worst is not None and worst > self.max_layer_residual:
            reasons.append(f"max layer residual {worst:.3g} > {self.max_layer_residual:.3g}")
        energy = record.strain_energy
        if self.max_strain_energy is not None and energy is not None and energy > self.max_strain_energy:
            reasons.append(f"strain energy {energy:.3g} meV/Å² > {self.max_strain_energy:.3g}")
        if self.max_length_mismatch is not None:
            a1, a2 = record.lattice_vectors
            mismatch = abs(np.linalg.norm(a1) - np.linalg.norm(a2))
            if mismatch > self.max_length_mismatch:
                reasons.append(f"length mismatch {mismatch:.3g} > {self.max_length_mismatch:.3g}")
        return reasons


# ===========================================================================
# 2. Raw matches -> candidate cells
# ===========================================================================
@dataclass
class CellMatch:
    """One commensurate cell as returned by ``match.filtermatches``, tidied up.

    ``lower_coeffs`` (rows n, n') and ``upper_coeffs`` (rows m, m') are the integer
    coordinates of the two cell vectors in the lower lattice and in the *rotated*
    upper lattice.
    """

    twist: float
    goodangle: float
    vectors: np.ndarray  # 2x2, rows a1, a2, in the lower block's frame
    lower_coeffs: np.ndarray  # 2x2 int
    upper_coeffs: np.ndarray  # 2x2 int
    residual: float  # max(delvec of a1, delvec of a2), in Å (after straining, if strained)
    lower_strain: Optional[np.ndarray] = None  # 2x2 strain (fraction) of a strained lower layer
    upper_strain: Optional[np.ndarray] = None  # 2x2 strain (fraction) of a strained upper layer

    @property
    def upper_lattice_key(self) -> tuple[int, ...]:
        """HNF of the upper coefficients: with large strain tolerances the same lower
        cell can meet different upper lattice points, which are different structures."""
        return tuple(hermite_normal_form(self.upper_coeffs).ravel().tolist())

    @property
    def strain(self) -> float:
        """Largest absolute principal strain of both layers (fraction; 0 = unstrained)."""
        return max(strain_magnitude(self.lower_strain), strain_magnitude(self.upper_strain))

    @property
    def index(self) -> int:
        """|det(lower_coeffs)|: cell area in units of the lower block's cell area (exact, integers)."""
        (a, b), (c, d) = self.lower_coeffs.tolist()
        return abs(int(a) * int(d) - int(b) * int(c))

    @property
    def lattice_key(self) -> tuple[int, ...]:
        """Basis-independent label of the lattice spanned by the cell (its HNF)."""
        return tuple(hermite_normal_form(self.lower_coeffs).ravel().tolist())

    def size_key(self) -> float:
        """|a1| + |a2|: prefer short, near-reduced bases among equivalent ones."""
        return float(np.linalg.norm(self.vectors, axis=1).sum())


def _row_to_parts(row: dict[str, Any]) -> tuple[np.ndarray, list[int], list[int], float]:
    vector = np.asarray(row["matchpoint"], dtype=float)
    return vector, [int(row["n1"]), int(row["n2"])], [int(row["m1"]), int(row["m2"])], float(row["delvec"])


def twist_offset(lower: MoireStructure) -> float:
    """Rotation (deg) of ``lower``'s top layer in ``lower``'s frame.

    ``absolute scan angle = twist_offset(lower) + twist``: the twist of the upper
    block is measured from the layer directly below it.
    """
    return float(lower.layer_rotations[-1])


def cell_from_pair(
    row_a: dict[str, Any], row_b: dict[str, Any], goodangle: float, offset: float = 0.0
) -> CellMatch:
    """Convert one ``filtermatches`` pair into a right-handed :class:`CellMatch`.

    ``match.filtermatches`` returns both (a, b) and (b, a); swapping to make
    ``a1 x a2 > 0`` maps both orderings onto the same right-handed cell, which is
    also what VASP prefers. ``offset`` (see :func:`twist_offset`) is subtracted from
    the scan angle so that ``CellMatch.twist`` is relative to the layer below.
    """
    v1, n1, m1, d1 = _row_to_parts(row_a)
    v2, n2, m2, d2 = _row_to_parts(row_b)
    cross = v1[0] * v2[1] - v1[1] * v2[0]
    if cross < 0:
        v1, v2, n1, n2, m1, m2 = v2, v1, n2, n1, m2, m1
    return CellMatch(
        twist=float(row_a["angle"]) - offset,
        goodangle=float(goodangle),
        vectors=np.array([v1, v2]),
        lower_coeffs=np.array([n1, n2], dtype=int),
        upper_coeffs=np.array([m1, m2], dtype=int),
        residual=max(d1, d2),
    )


def cells_from_run(results: list[dict[str, Any]], offset: float = 0.0) -> list[CellMatch]:
    """Flatten the output of ``match.run_and_filter`` into :class:`CellMatch` objects."""
    cells = []
    for block in results:
        for row_a, row_b, _extra in block["results"]:
            cells.append(cell_from_pair(row_a, row_b, block["goodangle"], offset))
    return cells


def hermite_normal_form(matrix: np.ndarray) -> np.ndarray:
    """Row-style Hermite normal form of a non-singular 2x2 integer matrix.

    Two integer bases (rows = basis vectors) span the same lattice exactly when
    they have the same HNF, so the HNF is a canonical "name" for a lattice.
    The result is ``[[g, x], [0, h]]`` with ``g, h > 0`` and ``0 <= x < h``.

    >>> hermite_normal_form(np.array([[3, -2], [2, 3]]))
    array([[ 1,  8],
           [ 0, 13]])
    """
    (a, b), (c, d) = (int(v) for v in matrix[0]), (int(v) for v in matrix[1])
    g, u, v = _extended_gcd(a, c)  # u*a + v*c = g = gcd(a, c)
    if g == 0:
        raise ValueError(f"singular coefficient matrix {matrix.tolist()}")
    top = (g, u * b + v * d)
    bottom_second = (a * d - b * c) // g  # = det / g, exact
    h = abs(bottom_second)
    if h == 0:
        raise ValueError(f"singular coefficient matrix {matrix.tolist()}")
    x = top[1] % h
    return np.array([[g, x], [0, h]], dtype=int)


def _extended_gcd(a: int, b: int) -> tuple[int, int, int]:
    """Return (g, u, v) with u*a + v*b = g = gcd(a, b) >= 0."""
    old_r, r = a, b
    old_u, u = 1, 0
    old_v, v = 0, 1
    while r != 0:
        quotient = old_r // r
        old_r, r = r, old_r - quotient * r
        old_u, u = u, old_u - quotient * u
        old_v, v = v, old_v - quotient * v
    if old_r < 0:
        old_r, old_u, old_v = -old_r, -old_u, -old_v
    return old_r, old_u, old_v


#: Residuals (Å) closer than this count as equal when choosing among equivalent cells: at
#: exact twists every description of a cell has a residual of ~1e-10 Å (rounding noise), and
#: letting that noise decide made the choice depend on the CPU's floating-point kernels.
RESIDUAL_RESOLUTION = 1e-8


def _best(cells: list[CellMatch]) -> CellMatch:
    """Deterministic choice among equivalent cells: lowest residual (to
    :data:`RESIDUAL_RESOLUTION`), then shortest, then by the vectors."""
    return min(cells, key=lambda c: (round(c.residual / RESIDUAL_RESOLUTION), round(c.size_key(), 6),
                                     c.vectors.round(6).ravel().tolist()))


def deduplicate(cells: list[CellMatch], keep_supercells: bool, cluster_tol: float) -> list[CellMatch]:
    """Collapse the many raw matches that describe the same structure.

    ``match.run_and_filter`` reports one cell many times. Three steps, each only
    removing *equivalent* descriptions (not physically different structures):

    1. Same twist, same good angle, same lattice (same HNF): sign flips, swapped
       vectors and alternative bases of one cell → keep one representative.
    2. Same twist and good angle, larger cell (integer multiple / supercell of a
       smaller cell found at the same twist) → dropped unless ``keep_supercells``.
    3. Same lattice at neighbouring grid twists (gap <= ``cluster_tol``): the same
       commensurate angle approximated by several grid points → keep the lowest
       residual one. (The notebooks did this with a 0.05° Theta clustering.)

    Returns the survivors sorted by twist.
    """
    # Step 1 + 2: work twist by twist.
    by_twist: dict[tuple[float, float], list[CellMatch]] = {}
    for cell in cells:
        by_twist.setdefault((cell.twist, cell.goodangle), []).append(cell)

    per_twist_survivors: list[CellMatch] = []
    for group in by_twist.values():
        if not keep_supercells:
            smallest = min(cell.index for cell in group)
            group = [cell for cell in group if cell.index == smallest]
        by_lattice: dict[tuple[int, ...], list[CellMatch]] = {}
        for cell in group:
            by_lattice.setdefault(cell.lattice_key, []).append(cell)
        per_twist_survivors.extend(_best(same) for same in by_lattice.values())

    # Step 3: neighbouring twists with the same lattice.
    by_lattice_all: dict[tuple[Any, ...], list[CellMatch]] = {}
    for cell in per_twist_survivors:
        by_lattice_all.setdefault((cell.goodangle, cell.lattice_key), []).append(cell)

    survivors: list[CellMatch] = []
    for group in by_lattice_all.values():
        for run in _split_into_angle_runs(group, cluster_tol):
            survivors.append(_best(run))
    return sorted(survivors, key=lambda c: (c.twist, c.goodangle, c.size_key()))


def lattice_rotation_order(lattice_vectors: np.ndarray, tol: float = 1e-4) -> int:
    """Largest n in (6, 4, 3, 2) such that a rotation by 360°/n maps the 2D lattice onto itself.

    A rotation maps the lattice onto itself if the rotated basis vectors have integer
    coordinates in the original basis. Every 2D lattice has n ≥ 2 (inversion).

    >>> lattice_rotation_order(np.eye(2)), lattice_rotation_order(np.array([[1.0, 0.0], [0.5, 3 ** 0.5 / 2]]))
    (4, 6)
    """
    vectors = np.ascontiguousarray(lattice_vectors, dtype=float)
    return _rotation_order(vectors.tobytes(), vectors.shape, tol)  # cached: called for every search


@lru_cache(maxsize=4096)
def _rotation_order(raw: bytes, shape: tuple[int, ...], tol: float) -> int:
    basis = np.frombuffer(raw).reshape(shape).T  # columns
    for order in (6, 4, 3):
        rotated = rotation_matrix_2d(360.0 / order) @ basis
        coordinates = np.linalg.solve(basis, rotated)
        rounded = np.round(coordinates)
        if bool((np.abs(coordinates - rounded) <= tol + 1e-5 * np.abs(rounded)).all()):  # np.allclose, faster
            return order
    return 2


def canonical_twist(twist: float, order: int, mirror: bool) -> float:
    """Representative of a twist modulo 360°/order (and modulo sign if ``mirror``).

    >>> canonical_twist(112.62, 4, False), canonical_twist(67.38, 4, True)
    (22.62, 22.62)
    """
    period = 360.0 / order
    reduced = twist % period
    if mirror:
        reduced = min(reduced, period - reduced)
    return round(reduced, 6) + 0.0


def merge_equivalent_twists(
    cells: list[CellMatch], upper: MoireStructure, mode: str, period_lattice: Optional[np.ndarray] = None
) -> list[CellMatch]:
    """Keep one cell per set of symmetry-equivalent twists (``mode`` = :data:`MERGE_MODES`).

    Convention: for an upper **single layer** whose lattice has an n-fold rotation, twists
    θ and θ + 360°/n give the same structure up to an in-plane translation of that layer
    (a different stacking registry); with ``"rotation+mirror"`` θ and −θ are also merged —
    mirror images (enantiomers), equal in energy but of opposite handedness. The lattice
    symmetry is used, not the atomic basis: if the basis breaks it, do not merge. Upper
    *blocks* are never merged (their symmetry can be lower than their cell's). Among
    equivalent cells of the same size the one with the smallest |twist| (then the lowest
    residual) is kept.
    """
    if mode == "none" or not upper.is_root or not cells:
        return cells
    order = lattice_rotation_order(upper.lattice_vectors if period_lattice is None else period_lattice)
    mirror = mode == "rotation+mirror"
    groups: dict[tuple[Any, ...], list[CellMatch]] = {}
    for cell in cells:
        key = (cell.goodangle, canonical_twist(cell.twist, order, mirror), round(abs(np.linalg.det(cell.vectors)), 4))
        groups.setdefault(key, []).append(cell)
    kept = [min(group, key=lambda c: (round(abs(c.twist), 6), c.residual)) for group in groups.values()]
    return sorted(kept, key=lambda c: (c.twist, c.goodangle, c.size_key()))


def _split_into_angle_runs(cells: list[CellMatch], cluster_tol: float) -> list[list[CellMatch]]:
    """Split cells into runs of consecutive twists (gaps <= ``cluster_tol``)."""
    ordered = sorted(cells, key=lambda c: c.twist)
    runs = [[ordered[0]]]
    for cell in ordered[1:]:
        if cell.twist - runs[-1][-1].twist <= cluster_tol + 1e-9:
            runs[-1].append(cell)
        else:
            runs.append([cell])
    return runs


# ===========================================================================
# 3. One pairwise search
# ===========================================================================
def rotation_matrix_2d(angle_deg: float) -> np.ndarray:
    """Anticlockwise 2x2 rotation by ``angle_deg`` (same convention as ``match.scan``)."""
    angle = np.deg2rad(angle_deg)
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


def layer_residuals(
    cell: np.ndarray,
    poscars: Sequence[str],
    rotations: Sequence[float],
    search_dirs: Sequence[PathLike] = (),
    strains: Optional[Sequence[np.ndarray]] = None,
) -> list[float]:
    """True commensurability error (Å) of ``cell`` with each primitive layer.

    For layer *i* with primitive vectors ``P_i``, strained by ``strains[i]`` (2x2,
    fractions, in the layer's own frame; ``None`` = unstrained) and rotated by
    ``rotations[i]``, each
    cell vector ``v`` is written in that layer's basis, rounded to integers and
    mapped back; the distance to ``v`` is the error. The result per layer is the
    worse of the two cell vectors.

    Unlike ``cumulative_residual`` (a max over the steps), this measures the
    final cell directly against every layer, so errors that grow when a
    cell is multiplied up in later rounds are included.
    """
    if strains is None:
        strains = [np.zeros((2, 2))] * len(poscars)
    residuals = []
    for poscar, rotation, strain in zip(poscars, rotations, strains):
        primitive = read_primitive(poscar, search_dirs)["in_plane"]
        # columns = strained, then rotated a, b
        basis = rotation_matrix_2d(rotation) @ (np.eye(2) + strain) @ primitive.T
        worst = 0.0
        for vector in cell:
            coords = np.linalg.solve(basis, vector)
            error = np.linalg.norm(basis @ np.round(coords) - vector)
            worst = max(worst, float(error))
        residuals.append(worst)
    return residuals


def _max_ignoring_none(*values: Optional[float]) -> float:
    return max(value for value in values if value is not None)


def _clean(strain: np.ndarray) -> np.ndarray:
    """Set float noise (|ε| < 1e-9, i.e. 1e-7 %) to exactly 0, so an unneeded strain reads as 0."""
    strain = np.array(strain, dtype=float)
    strain[np.abs(strain) < 1e-9] = 0.0
    return strain


def record_from_cell(
    lower: MoireStructure,
    upper: MoireStructure,
    cell: CellMatch,
    search_dirs: Sequence[PathLike] = (),
    layer_elastic: Optional[Sequence[Optional[Elastic]]] = None,
    search_box: Optional[dict[str, Any]] = None,
) -> MoireStructure:
    """Build the child record for ``lower`` + ``upper`` combined at ``cell``.

    Lists are concatenated lower-first. The upper block is rotated as a rigid unit:
    its bottom layer ends up at (rotation of the lower block's top layer + twist),
    and its other layers keep their rotations relative to that bottom layer.
    A strained parent (only possible for a level-0 layer) contributes its new strain;
    otherwise the parent's ``layer_strains`` are inherited unchanged.
    ``layer_elastic`` (one entry per layer of the child) gives ``strain_energy``;
    ``search_box`` (adaptive searches) records the n range the search reached.
    """
    upper_base = twist_offset(lower) + cell.twist
    rotations = list(lower.layer_rotations) + [upper_base + rotation for rotation in upper.layer_rotations]
    poscars = list(lower.source_poscar) + list(upper.source_poscar)
    n_layers = lower.n_layers + upper.n_layers
    lower_strains = lower.strain_tensors() if cell.lower_strain is None else [_clean(cell.lower_strain)]
    upper_strains = upper.strain_tensors() if cell.upper_strain is None else [_clean(cell.upper_strain)]
    strains = lower_strains + upper_strains
    return MoireStructure(
        level=n_layers - 1,
        n_layers=n_layers,
        material=list(lower.material) + list(upper.material),
        parents=[lower.id, upper.id],
        twist=cell.twist,
        lattice_vectors=cell.vectors,
        residual=cell.residual,
        cumulative_residual=_max_ignoring_none(cell.residual, lower.cumulative_residual, upper.cumulative_residual),
        source_poscar=poscars,
        units=lower.units,
        twist_sequence=list(lower.twist_sequence) + list(upper.twist_sequence) + [cell.twist],
        layer_rotations=rotations,
        layer_residuals=layer_residuals(cell.vectors, poscars, rotations, search_dirs, strains),
        coefficients={"lower": cell.lower_coeffs.tolist(), "upper": cell.upper_coeffs.tolist()},
        layer_strains=[(100.0 * strain).tolist() for strain in strains],  # stored in percent
        strain_energy=None if layer_elastic is None else strain_energy(strains, list(layer_elastic)),
        search_box=None if search_box is None else dict(search_box),
    )


def strain_cells(
    cells: list[CellMatch],
    lower: MoireStructure,
    upper: MoireStructure,
    params: SearchParams,
    limits: tuple[float, float],
    elastic: tuple[Optional[Elastic], Optional[Elastic]] = (None, None),
) -> list[CellMatch]:
    """Turn near-coincidences into exactly commensurate, strained cells.

    ``limits`` are the strain limits (fractions) of the lower and the upper block.

    1. Group the raw matches by (good angle, lower lattice, upper lattice) and keep
       one per run of neighbouring grid angles (lowest unstrained residual).
    2. Solve for the strain of each (:func:`MLM.strain.fit_strain`); drop it if a
       layer would exceed its limit — such cells are not commensurate within the
       job's rules, so they are not candidates at all.
       The fit also corrects the twist; a cell whose exact twist falls outside the
       requested window ``[degmin, degmax)`` is dropped as well, and so is a cell that
       the allowed strain cannot close (residual > ``strain_residual_tol``).
    3. The same structure reached from several runs: keep the smallest strain.
    4. Unless ``keep_supercells``, keep only the smallest cell at each exact twist.
    """
    offset = twist_offset(lower)
    groups: dict[tuple[Any, ...], list[CellMatch]] = {}
    for cell in cells:
        groups.setdefault((cell.goodangle, cell.lattice_key, cell.upper_lattice_key), []).append(cell)

    best_per_structure: dict[tuple[Any, ...], CellMatch] = {}
    for key, group in groups.items():
        for run in _split_into_angle_runs(group, params.cluster_tol):
            start = _best(run)
            fit = fit_strain(start.vectors, upper.lattice_vectors, start.upper_coeffs,
                             offset + start.twist, params.strain_mode, *limits, *elastic)
            twist = start.twist + fit.twist_correction
            closed = fit.residual <= params.strain_residual_tol
            if not closed or not fit.within(*limits) or not params.degmin <= twist < params.degmax:
                continue
            strained = replace(start, twist=twist, vectors=fit.cell,
                               residual=fit.residual, lower_strain=fit.lower_strain, upper_strain=fit.upper_strain)
            current = best_per_structure.get(key)
            if current is None or strained.strain < current.strain:
                best_per_structure[key] = strained

    survivors = list(best_per_structure.values())
    if not params.keep_supercells:
        by_twist: dict[tuple[float, float], list[CellMatch]] = {}
        for cell in survivors:
            by_twist.setdefault((round(cell.twist, 6), cell.goodangle), []).append(cell)
        survivors = []
        for group in by_twist.values():
            smallest = min(cell.index for cell in group)
            survivors.extend(cell for cell in group if cell.index == smallest)
    return sorted(survivors, key=lambda c: (c.twist, c.goodangle, c.strain, c.size_key()))


def find_candidates(
    lower: MoireStructure,
    upper: MoireStructure,
    params: SearchParams,
    search_dirs: Sequence[PathLike] = (),
    strain_limits: tuple[float, float] = (0.0, 0.0),
    layer_elastic: Optional[Sequence[Optional[Elastic]]] = None,
    twist_window: Optional[tuple[float, float]] = None,
) -> list[MoireStructure]:
    """All commensurate cells of ``lower`` + twisted ``upper`` (no residual filters).

    The only selection applied is the good-angle match inside
    ``match.run_and_filter`` (plus de-duplication if ``params.dedupe``).

    ``strain_limits`` = (lower, upper) maximum strain in **percent** (0 = rigid). Only
    level-0 layers can be strained (blocks built in earlier rounds stay rigid). With a
    limit, the scan tolerance is widened so that near-coincidences needing up to that
    strain are found, and each is then strained to an exact match (:func:`strain_cells`).

    ``layer_elastic``: optional :class:`~MLM.strain.Elastic` constants, one per layer of the
    combined stack (lower's layers, then upper's). They make the strain sharing minimise
    the elastic energy and fill in ``strain_energy`` (meV/Å²).

    ``twist_window`` = (low, high): test only the twists in it (fast scanner; used by the
    flip/mirror pruning of :mod:`MLM.stack_symmetry`).

    >>> root = MoireStructure.from_poscar("moire_structures/bto/bto_1-layer.vasp", "bto")
    >>> params = SearchParams(degmin=22.0, degmax=23.0, nmin=-10, nmax=10, goodangles=(90.0,))
    >>> [round(c.twist, 2) for c in find_candidates(root, root, params)]   # doctest: +SKIP
    [22.62]
    """
    if lower.units != upper.units:
        raise ValueError(f"unit mismatch: {lower.units} vs {upper.units}")
    limits = (strain_limits[0] / 100.0, strain_limits[1] / 100.0)  # percent -> fraction
    for block, limit in ((lower, limits[0]), (upper, limits[1])):
        if limit < 0:
            raise ValueError(f"strain limits must be >= 0, got {strain_limits}")
        if limit > 0 and not block.is_root:
            raise ValueError(f"only level-0 layers can be strained; {block.id} is a {block.n_layers}-layer block")
    strained = limits[0] > 0 or limits[1] > 0

    degmin, degmax = params.window_for(lower)
    a1, a2 = lower.lattice_vectors
    g1, g2 = upper.lattice_vectors
    tolerance, relative = params.dtol, 0.0
    if strained and params.scanner == "match":
        # match.scan only knows one global tolerance: widen it to the largest |m| searched.
        tolerance = scan_tolerance(params.dtol, sum(limits), max(abs(params.nmin), abs(params.nmax)),
                                   lower.lattice_vectors, upper.lattice_vectors, params.degstep)
    elif strained:
        # A strain ε shifts the upper coordinates by ≈ ε·|m|; the grid adds up to Δθ/2 rad·|m|.
        # A tolerance proportional to |m| (with a 25 % margin) keeps the per-angle match list
        # free of junk, so the real candidates are not cut by the 25-per-angle cap.
        relative = 1.25 * (sum(limits) + np.deg2rad(params.degstep) / 2)
    search_box: Optional[dict[str, Any]] = None
    if twist_window is not None and params.scanner == "match":
        raise ValueError("twist_window needs scanner='fast'")
    if params.scanner == "match":
        results = run_and_filter(a1, a2, g1, g2, degmin=degmin, degmax=degmax, degstep=params.degstep,
                                 dtol=tolerance, nmin=params.nmin, nmax=params.nmax,
                                 goodangles=list(params.goodangles))
    else:
        cap: Optional[int]
        if params.max_matches_per_angle == "auto":
            cap = STRAINED_MATCHES_PER_ANGLE if strained else 25
        else:
            cap = params.max_matches_per_angle  # type: ignore[assignment]  # int or None (validated)
        angles = params.angles_for(lower, twist_window)
        scan = _scanner(lower, upper, params, angles, tolerance, relative, strained, search_dirs)
        if params.n_step is None or strained:
            points = fastscan.lattice_points(params.nmin, params.nmax, params.include_axes)
            results = _filter_rows(lower, scan(points, cap), params.goodangles)
            if params.n_step is not None:  # adaptive range is for rigid searches; strained ones keep the box
                search_box = {"nmin": params.nmin, "nmax": params.nmax, "stopped_by": "fixed (strained)"}
        else:
            results, search_box = _adaptive_scan(lower, upper, params, cap, scan)
    cells = cells_from_run(results, offset=twist_offset(lower))
    if params.max_cell_area is not None:
        cells = [cell for cell in cells if abs(np.linalg.det(cell.vectors)) <= params.max_cell_area * (1 + 1e-9)]
    if layer_elastic is not None and len(layer_elastic) != lower.n_layers + upper.n_layers:
        raise ValueError(f"layer_elastic needs {lower.n_layers + upper.n_layers} entries, got {len(layer_elastic)}")
    roots_elastic: tuple[Optional[Elastic], Optional[Elastic]] = (None, None)
    if layer_elastic is not None:
        roots_elastic = (layer_elastic[0] if lower.is_root else None,
                         layer_elastic[lower.n_layers] if upper.is_root else None)
    if strained and cells:
        cells = strain_cells(cells, lower, upper, params, limits, roots_elastic)
    elif params.dedupe and cells:
        cells = deduplicate(cells, params.keep_supercells, params.cluster_tol)
    cells = merge_equivalent_twists(cells, upper, params.merge_equivalent_twists)
    return [record_from_cell(lower, upper, cell, search_dirs, layer_elastic, search_box) for cell in cells]


# --- adaptive n range ---------------------------------------------------------------
#: Safety factor on the length bounds of the adaptive search: cells found on a twist grid
#: are commensurate only within the tolerances, so their vectors are not exact lattice vectors.
BOUND_MARGIN = 1.02


def _filter_rows(lower: MoireStructure, rows: list[dict[str, Any]],
                 goodangles: Sequence[float]) -> list[dict[str, Any]]:
    """Raw matches -> ``run_and_filter`` results (``match.filtermatches`` per good angle;
    :func:`fastscan.filter_rows` gives the same output without building a DataFrame)."""
    if not rows:
        return []
    a1, a2 = lower.lattice_vectors
    return [{"goodangle": good, "results": fastscan.filter_rows(a1, a2, rows, good)} for good in goodangles]


def shortest_vector_length(vectors: np.ndarray) -> float:
    """Length of the shortest non-zero vector of the 2D lattice (Lagrange–Gauss reduction).

    >>> round(shortest_vector_length(np.array([[1.0, 0.0], [7.0, 1.0]])), 6)
    1.0
    """
    u, v = (np.asarray(row, dtype=float) for row in vectors)
    if u @ u > v @ v:
        u, v = v, u
    while True:
        v = v - round(float(u @ v) / float(u @ u)) * u
        if v @ v >= u @ u:
            return float(np.sqrt(u @ u))
        u, v = v, u


def cells_have_equal_sides(lower: MoireStructure, upper: MoireStructure, params: SearchParams) -> bool:
    """True if every cell the search keeps has two equally long vectors.

    Two hexagonal lattices (or two square ones) twisted about a common point share a
    hexagonal (square) lattice, and its smallest cells at 60°/120° (90°) are rhombi
    (squares): a 60° cell with sides a, b has area √3/2·ab, and a primitive one needs
    ab = c² with a, b >= c, so a = b = c. Unequal cells are supercells, which are
    dropped unless ``keep_supercells``. This allows a much tighter length bound.
    """
    if params.keep_supercells:
        return False
    orders = (lattice_rotation_order(lower.lattice_vectors), lattice_rotation_order(upper.lattice_vectors))
    if orders == (6, 6):
        return all(abs(g - 60.0) < 1e-8 or abs(g - 120.0) < 1e-8 for g in params.goodangles)
    if orders == (4, 4):
        return all(abs(g - 90.0) < 1e-8 for g in params.goodangles)
    return False


def unscanned_area_bound(lower: MoireStructure, goodangles: Sequence[float], m: int, equal_sides: bool) -> float:
    """Lower bound (Å²) on the area of any cell that uses a lattice point with max|n_i| >= m.

    Such a point is at least m·h long, h = |det A| / max|a_i| (the smallest height of the
    lower cell). The cell's other vector is at least as long (``equal_sides``) or at least
    the shortest lattice vector, and the area is |v1||v2|·sin(good angle).
    """
    coefficient, power = _area_bound_form(lower, goodangles, equal_sides)
    return coefficient * m ** power


def _area_bound_form(lower: MoireStructure, goodangles: Sequence[float], equal_sides: bool) -> tuple[float, int]:
    """(c, p) with :func:`unscanned_area_bound` = c·m^p (p = 2 for equal sides, else 1)."""
    vectors = lower.lattice_vectors
    height = abs(np.linalg.det(vectors)) / np.linalg.norm(vectors, axis=1).max()
    sine = min(abs(np.sin(np.deg2rad(g))) for g in goodangles)
    if equal_sides:
        return float((height / BOUND_MARGIN) ** 2 * sine), 2
    return float(height / BOUND_MARGIN * shortest_vector_length(vectors) / BOUND_MARGIN * sine), 1


def _smallest_m_beyond(area: float, coefficient: float, power: int) -> int:
    """Smallest m >= 1 with c·m^p > area."""
    m = max(1, math.floor((area / coefficient) ** (1.0 / power)))
    while m > 1 and coefficient * (m - 1) ** power > area:  # guard against rounding of the root
        m -= 1
    while coefficient * m ** power <= area:
        m += 1
    return m


#: ``scan(points, cap)`` -> rows of ``fastscan.scan_points`` for one search (:func:`_scanner`).
_Scan = Callable[[np.ndarray, Optional[int]], list[dict[str, Any]]]


def _scanner(lower: MoireStructure, upper: MoireStructure, params: SearchParams, angles: np.ndarray,
             tolerance: float, relative: float, strained: bool, search_dirs: Sequence[PathLike]) -> _Scan:
    """The scan of one search: by integer norms where :func:`_exact_lattices` allows it
    (unless ``params.algebraic is False``), else numerically (``fastscan.scan_points``)."""
    A, G = lower.lattice_vectors.T, upper.lattice_vectors.T
    exact = None
    if params.algebraic is not False and not strained and relative == 0 and params.twists is not None:
        exact = _exact_lattices(lower, upper, search_dirs)
    if params.algebraic and exact is None:
        raise ValueError(f"algebraic=True, but {lower.id} + {upper.id} are not rigid blocks of one hexagonal or "
                         f"square layer searched at exact twists")
    if exact is not None:
        root, KA, KG = exact
        return lambda points, cap: exact_scan.scan_points_exact(A, G, KA, KG, root, angles, tolerance, points, cap)
    # A grid: coarse pass + the fine angles that can match. Not for strained searches: their wide tolerance
    # matches nearly everywhere, and fitting the strain of those matches is what takes their time.
    if params.twists is None and params.refine is not False and relative == 0:
        return lambda points, cap: fastscan.scan_points_refined(A, G, angles, params.degstep, tolerance, points, cap,
                                                                relative)
    return lambda points, cap: fastscan.scan_points(A, G, angles, tolerance, points, cap, relative, inverse=True)


@lru_cache(maxsize=256)
def _root_lattice(poscar: str, search_dirs: tuple[str, ...]) -> Optional[exact_scan.RootLattice]:
    try:
        return exact_scan.root_lattice(read_primitive(poscar, search_dirs)["in_plane"])
    except (FileNotFoundError, ValueError):
        return None


def _exact_lattices(lower: MoireStructure, upper: MoireStructure, search_dirs: Sequence[PathLike]
                    ) -> Optional[tuple[exact_scan.RootLattice, np.ndarray, np.ndarray]]:
    """(root lattice, integer cell coordinates of lower and upper) if both blocks are rigid
    stacks of one hexagonal or square layer, else None."""
    poscars = set(lower.source_poscar) | set(upper.source_poscar)
    if len(poscars) != 1 or lower.is_strained or upper.is_strained or lower.units != upper.units:
        return None
    root = _root_lattice(str(poscars.pop()), tuple(str(d) for d in search_dirs))
    if root is None:
        return None
    KA = exact_scan.integer_coordinates(lower.lattice_vectors, root)
    KG = exact_scan.integer_coordinates(upper.lattice_vectors, root)
    if KA is None or KG is None:
        return None
    return root, KA, KG


def _adaptive_scan(lower: MoireStructure, upper: MoireStructure, params: SearchParams, cap: Optional[int],
                   scan: _Scan) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """``run_and_filter`` results with the n range grown per search (``params.n_step``).

    - With ``max_cell_area``: the box is the smallest one outside which every cell is
      larger than the budget (so every cell within the budget is found), capped at
      ``n_limit``. One scan, whatever ``nmin``/``nmax`` say.
    - Without: start with ``nmin``/``nmax`` and add shells of width ``n_step`` until no
      unscanned point can belong to a cell smaller than the smallest one found (or
      ``n_limit``). Raw matches of all shells are kept, so a cell can combine vectors from
      different shells; the per-angle cap is applied to their union.

    Returns the results and ``search_box`` = {nmin, nmax, stopped_by} for the records;
    ``stopped_by`` is "budget", "smallest" or "n_limit" (the box hit ``n_limit`` first, so
    larger cells than reported may exist).
    """
    assert params.n_step is not None and params.n_limit is not None
    coefficient, power = _area_bound_form(lower, params.goodangles, cells_have_equal_sides(lower, upper, params))
    n_limit = params.n_limit
    lowest, highest = -n_limit, n_limit + 1  # |n| <= n_limit, as range(lowest, highest)

    def bound(lo: int, hi: int) -> float:  # area bound for points outside range(lo, hi)²
        return coefficient * min(hi, 1 - lo) ** power

    if params.max_cell_area is not None:
        m = min(_smallest_m_beyond(params.max_cell_area, coefficient, power), highest)
        lo, hi = max(1 - m, lowest), min(m, highest)
        reason = "budget" if bound(lo, hi) > params.max_cell_area else "n_limit"
        rows = scan(fastscan.lattice_points(lo, hi, params.include_axes), cap)
        return _filter_rows(lower, rows, params.goodangles), {"nmin": lo, "nmax": hi, "stopped_by": reason}

    lo, hi = params.nmin, params.nmax
    scanned: Optional[tuple[int, int]] = None
    rows = []
    while True:
        shell = fastscan.shell_points((lo, hi), scanned, params.include_axes)
        rows.extend(scan(shell, None))
        results = _filter_rows(lower, fastscan.cap_per_angle(rows, cap), params.goodangles)
        cells = cells_from_run(results)
        if cells and bound(lo, hi) > min(abs(np.linalg.det(c.vectors)) for c in cells) * (1 + 1e-9):
            reason = "smallest"
            break
        if lo <= lowest and hi >= highest:
            reason = "n_limit"
            break
        scanned = (lo, hi)
        lo, hi = max(lo - params.n_step, lowest), min(hi + params.n_step, highest)
    return results, {"nmin": lo, "nmax": hi, "stopped_by": reason}


def search_pair(
    lower: MoireStructure,
    upper: MoireStructure,
    params: SearchParams,
    filters: Optional[Filters] = None,
    search_dirs: Sequence[PathLike] = (),
    strain_limits: tuple[float, float] = (0.0, 0.0),
    layer_elastic: Optional[Sequence[Optional[Elastic]]] = None,
) -> list[MoireStructure]:
    """Commensurate cells of ``lower`` + twisted ``upper`` that pass ``filters``.

    This is the atomic operation of the whole N-layer search. ``upper`` is rotated
    rigidly by the swept twist, measured from ``lower``'s top layer (the layer
    directly below ``upper``'s bottom layer). Each returned record
    has ``parents = [lower.id, upper.id]``.

    >>> root = MoireStructure.from_poscar("moire_structures/bto/bto_1-layer.vasp", "bto")
    >>> params = SearchParams(degmin=22.0, degmax=23.0, nmin=-10, nmax=10, goodangles=(90.0,))
    >>> bilayers = search_pair(root, root, params, Filters(max_residual=1e-3))   # doctest: +SKIP
    >>> bilayers[0].twist, bilayers[0].residual                                  # doctest: +SKIP
    (22.620000000000097, 3.39e-05)
    """
    filters = filters or Filters()
    candidates = find_candidates(lower, upper, params, search_dirs, strain_limits, layer_elastic)
    return [candidate for candidate in candidates if filters.passes(candidate)]


# ===========================================================================
# 4. Pairing planner (pure functions, no I/O)
# ===========================================================================
#: A block of consecutive layers, as a half-open range [start, stop) of layer indices.
Span = tuple[int, int]


@dataclass(frozen=True)
class Step:
    """One entry of a round: combine ``lower`` and ``upper``, or carry ``lower`` forward.

    >>> Step((0, 2), (2, 3)).result
    (0, 3)
    >>> Step((2, 3), None).is_carry
    True
    """

    lower: Span
    upper: Optional[Span] = None

    @property
    def is_carry(self) -> bool:
        """True if this block has no partner in this round (odd leftover)."""
        return self.upper is None

    @property
    def result(self) -> Span:
        """The block this step produces."""
        return self.lower if self.upper is None else (self.lower[0], self.upper[1])

    @property
    def interface(self) -> Optional[int]:
        """Which pair of adjacent layers this step joins: ``k`` = layer k | layer k+1 (1-based).

        Because a twist is measured from the layer directly below, every merge sets
        exactly one interface: the lower block's top layer against the upper block's
        bottom layer. Each of the N-1 interfaces is set by exactly one step.

        >>> Step((0, 2), (2, 3)).interface   # L1-2 + L3: layer 2 | layer 3
        2
        >>> Step((2, 3), None).interface is None
        True
        """
        return None if self.upper is None else self.upper[0]

    def __str__(self) -> str:
        def name(span: Span) -> str:
            first, last = span[0] + 1, span[1]  # 1-based layer numbers for humans
            return f"L{first}" if first == last else f"L{first}-{last}"

        if self.upper is None:
            return f"carry {name(self.lower)}"
        return f"{name(self.lower)} + {name(self.upper)} -> {name(self.result)}"

    @property
    def upper_span(self) -> Span:
        """``upper`` for a merge step (raises for a carry, which has no upper block)."""
        if self.upper is None:
            raise ValueError(f"{self} carries a block forward; it has no upper block")
        return self.upper


def plan_rounds(n_layers: int) -> list[list[Step]]:
    """Tournament-tree plan: pair adjacent blocks each round, carry an odd leftover.

    >>> [[str(step) for step in round_] for round_ in plan_rounds(3)]
    [['L1 + L2 -> L1-2', 'carry L3'], ['L1-2 + L3 -> L1-3']]
    >>> len(plan_rounds(1)), len(plan_rounds(2)), len(plan_rounds(5))
    (0, 1, 3)
    """
    if n_layers < 1:
        raise ValueError(f"need at least one layer, got {n_layers}")
    blocks: list[Span] = [(i, i + 1) for i in range(n_layers)]
    rounds: list[list[Step]] = []
    while len(blocks) > 1:
        steps = []
        for position in range(0, len(blocks) - 1, 2):
            steps.append(Step(blocks[position], blocks[position + 1]))
        if len(blocks) % 2 == 1:
            steps.append(Step(blocks[-1], None))
        rounds.append(steps)
        blocks = [step.result for step in steps]
    return rounds


def format_plan(plan: list[list[Step]]) -> str:
    """Multi-line description of a plan, one round per line."""
    lines = []
    for number, steps in enumerate(plan, start=1):
        lines.append(f"round {number}: " + ", ".join(str(step) for step in steps))
    return "\n".join(lines) if lines else "(single layer: nothing to combine)"


# ===========================================================================
# 5. Per-round parameters and the tree driver
# ===========================================================================
@dataclass
class SearchSchedule:
    """Search parameters: a ``default``, overrides per round, and overrides per interface.

    Overrides are applied in this order (later wins):

    1. ``default``
    2. ``rounds[r]`` — e.g. a larger n range for rounds >= 2, where the lower "lattice"
       is a moiré cell;
    3. ``interfaces[k]`` — settings for the twist between layer k and layer k+1
       (1-based), typically the angle window ``degmin``/``degmax``.

    >>> schedule = SearchSchedule(SearchParams(nmin=-10, nmax=10), {2: {"nmin": -40, "nmax": 40}},
    ...                           interfaces={2: {"degmin": 36.0, "degmax": 38.0}})
    >>> schedule.params_for_round(1).nmax, schedule.params_for_round(2).nmax
    (10, 40)
    >>> p = schedule.params_for_round(2, interface=2)
    >>> p.nmax, p.degmin, p.degmax
    (40, 36.0, 38.0)
    """

    default: SearchParams = field(default_factory=SearchParams)
    rounds: dict[int, dict[str, Any]] = field(default_factory=dict)
    interfaces: dict[int, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.rounds = {int(number): dict(overrides) for number, overrides in self.rounds.items()}
        self.interfaces = {int(number): dict(overrides) for number, overrides in self.interfaces.items()}
        # Validate every override early, so that a typo fails before any searching.
        for number, overrides in self.rounds.items():
            self._apply(self.default, overrides, f"round {number}")
        for number, overrides in self.interfaces.items():
            if number < 1:
                raise ValueError(f"interface numbers start at 1 (layer 1 | layer 2), got {number}")
            self._apply(self.default, overrides, f"interface {number}")

    @staticmethod
    def _apply(params: SearchParams, overrides: dict[str, Any], where: str) -> SearchParams:
        unknown = set(overrides) - set(SearchParams.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown search parameter(s) for {where}: {sorted(unknown)}")
        return replace(params, **overrides)

    def params_for_round(self, round_number: int, interface: Optional[int] = None) -> SearchParams:
        """``default`` + this round's overrides (+ this interface's overrides, if given)."""
        params = self._apply(self.default, self.rounds.get(round_number, {}), f"round {round_number}")
        if interface is not None:
            params = self._apply(params, self.interfaces.get(interface, {}), f"interface {interface}")
        return params

    def params_for_step(self, round_number: int, step: Step) -> SearchParams:
        """Parameters for one step of the plan (round + the interface it joins)."""
        return self.params_for_round(round_number, step.interface)

    def with_max_cell_area(self, area: float) -> "SearchSchedule":
        """A copy in which every search keeps cells of at most ``area`` Å² (the smaller of
        ``area`` and any ``max_cell_area`` already set, in the default or an override).

        >>> SearchSchedule(SearchParams(max_cell_area=500.0)).with_max_cell_area(800.0).default.max_cell_area
        500.0
        """
        def capped(value: Optional[float]) -> float:
            return area if value is None else min(float(value), area)

        def overrides(table: dict[int, dict[str, Any]]) -> dict[int, dict[str, Any]]:
            return {number: (dict(o, max_cell_area=capped(o["max_cell_area"])) if "max_cell_area" in o else dict(o))
                    for number, o in table.items()}

        default = replace(self.default, max_cell_area=capped(self.default.max_cell_area))
        return SearchSchedule(default, overrides(self.rounds), overrides(self.interfaces))

    @classmethod
    def notebook_defaults(cls, goodangles: Sequence[float] = (90.0,), max_round: int = 10) -> "SearchSchedule":
        """The settings of the notebooks: round 1 at n = ±10, every later round at ±40."""
        default = SearchParams(degmin=1.0, degmax=45.0, degstep=0.01, dtol=5e-4, nmin=-10, nmax=10,
                               goodangles=tuple(goodangles))
        later = {number: {"nmin": -40, "nmax": 40} for number in range(2, max_round + 1)}
        return cls(default, later)

    def to_dict(self) -> dict[str, Any]:
        """Plain dict in the stack-spec layout (``default`` + ``rounds`` + ``interfaces``).

        Parameters of :data:`OPTIONAL_PARAMS` are left out while unset, so the spec of a
        job that does not use them is the same as before they existed (resume compares it).
        """
        default = asdict(self.default)
        default["goodangles"] = list(default["goodangles"])
        for key in OPTIONAL_PARAMS:
            if default[key] is None:
                del default[key]
        if "twists" in default:
            default["twists"] = list(default["twists"])
        return {
            "default": default,
            "rounds": {number: dict(o) for number, o in self.rounds.items()},
            "interfaces": {number: dict(o) for number, o in self.interfaces.items()},
        }


@dataclass
class StepReport:
    """What happened (or, in a dry run, what would happen) for one step."""

    round_number: int
    step: Step
    n_lower: Optional[int]  # candidates of the lower block going into this step
    n_upper: Optional[int]
    n_found: Optional[int] = None  # candidates produced (all, incl. rejected)
    n_passed: Optional[int] = None  # of which passed the filters
    seconds: Optional[float] = None
    cost_per_search: Optional[int] = None
    n_predicted: Optional[int] = None  # dry run: candidates known in closed form (_predicted_bilayers)

    @property
    def n_searches(self) -> Optional[int]:
        """Number of ``search_pair`` calls = product of the two candidate counts."""
        if self.step.is_carry:
            return 0
        if self.n_lower is None or self.n_upper is None:
            return None
        return self.n_lower * self.n_upper

    def __str__(self) -> str:
        if self.step.is_carry:
            return f"round {self.round_number}: {self.step} ({self.n_lower} candidates)"
        def count(value: Optional[int]) -> str:
            return "?" if value is None else str(value)

        if self.n_searches is None:
            searches = "? searches (known once the previous round has run)"
        else:
            searches = f"{self.n_searches} searches"
        text = f"round {self.round_number}: {self.step}: {count(self.n_lower)} x {count(self.n_upper)} = {searches}"
        if self.n_found is not None:
            text += f" -> {self.n_found} candidates, {self.n_passed} passed filters ({self.seconds:.1f} s)"
        elif self.n_predicted is not None:
            text += f" -> {self.n_predicted} candidates (exact, closed form)"
        return text


@dataclass
class StackResult:
    """Outcome of :func:`build_stack`.

    ``final`` holds the full-stack candidates that passed the filters; every
    candidate (passing or not, all levels) is on disk under ``run_dir``. For SQLite runs
    ``final`` is a :class:`~MLM.index.RecordList`: the records are read from the run
    directory when used, so that a run can find more structures than fit in memory.
    """

    run_dir: Path
    plan: list[list[Step]]
    reports: list[StepReport]
    final: Sequence[MoireStructure]
    dry_run: bool = False
    status: str = "finished"  # "finished", or "stopped" if should_stop() ended the run early

    def summary(self) -> str:
        """Readable multi-line summary (plan + per-step counts)."""
        header = "DRY RUN — nothing searched" if self.dry_run else f"run directory: {self.run_dir}"
        lines = [header, format_plan(self.plan)] + [str(report) for report in self.reports]
        if not self.dry_run:
            lines.append(f"full-stack candidates passing filters: {len(self.final)}")
        return "\n".join(lines)


def job_to_spec_dict(
    name: str,
    layers: Sequence[MoireStructure],
    schedule: SearchSchedule,
    filters: Filters,
    output_dir: PathLike,
    strain_limits: Optional[Sequence[float]] = None,
    elastic: Optional[Sequence[Optional[Elastic]]] = None,
    max_atoms: Optional[int] = None,
    symmetry: str = "none",
) -> dict[str, Any]:
    """The stack-spec dict equivalent to a ``build_stack`` call (for ``stack_spec.yaml``).

    A layer's ``strain`` (percent), ``max_atoms`` and ``symmetry`` are written only when set.
    """
    limits = strain_limits if strain_limits is not None else [0.0] * len(layers)
    layer_entries = []
    constants = list(elastic) if elastic is not None else [None] * len(layers)
    for layer, limit, layer_constants in zip(layers, limits, constants):
        entry: dict[str, Any] = {"poscar": layer.source_poscar[0], "material": layer.material[0]}
        if limit:
            entry["strain"] = float(limit)
        if layer_constants is not None:
            entry["young"] = float(layer_constants.young)
            entry["poisson"] = float(layer_constants.poisson)
        layer_entries.append(entry)
    spec: dict[str, Any] = {
        "name": name,
        "output_dir": str(output_dir),
        "layers": layer_entries,
        "search": schedule.to_dict(),
        "filters": asdict(filters),
    }
    if max_atoms is not None:
        spec["max_atoms"] = int(max_atoms)
    if symmetry != "none":
        spec["symmetry"] = symmetry
    return spec


def stack_atoms_per_area(layers: Sequence[MoireStructure], search_dirs: Sequence[PathLike] = ()) -> float:
    """Atoms per Å² of cell area of the whole (unstrained) stack: the sum over its layers.

    >>> root = MoireStructure.from_poscar("moire_structures/graphene/graphene_monolayer.vasp", "graphene")
    >>> round(stack_atoms_per_area([root] * 5), 4)
    1.8968
    """
    total = 0.0
    for layer in layers:
        for poscar in layer.source_poscar:
            primitive = read_primitive(poscar, search_dirs)
            total += len(primitive["coords"]) / abs(np.linalg.det(primitive["in_plane"]))
    return float(total)


def build_stack(
    layers: Sequence[MoireStructure],
    schedule: Optional[SearchSchedule] = None,
    filters: Optional[Filters] = None,
    run_dir: PathLike = "runs/stack",
    dry_run: bool = False,
    max_candidates: Optional[int] = None,
    search_dirs: Sequence[PathLike] = (),
    spec: Optional[dict[str, Any]] = None,
    log: Optional[Callable[[str], None]] = print,
    strain_limits: Optional[Sequence[float]] = None,
    workers: Optional[int] = 1,
    resume: bool = False,
    should_stop: Optional[Callable[[], bool]] = None,
    progress_callback: Optional[Callable[[dict[str, Any]], None]] = None,
    index_format: str = "csv",
    elastic: Optional[Sequence[Any]] = None,
    max_atoms: Optional[int] = None,
    yaml_files: Optional[bool] = None,
    symmetry: str = "none",
) -> StackResult:
    """Build every commensurate N-layer cell by a tournament-tree reduction.

    ``layers`` are level-0 records in stacking order (bottom first). Round 1
    pairs adjacent layers (1,2), (3,4), …; later rounds pair adjacent blocks,
    using each block's moiré cell as the effective lattice; an odd leftover is
    carried forward. *Every* candidate that passes ``filters`` goes on to the next
    round (no top-K cap), and every candidate — rejected ones included — is
    written to ``<run_dir>/yamls`` and listed in ``<run_dir>/index.csv``.

    - ``dry_run=True`` returns the plan and the number of searches known up front
      without searching or writing anything.
    - ``max_candidates`` is a deliberately unimplemented hook for a future top-K
      cap (DESIGN.md §10); passing a value raises ``NotImplementedError``.
    - ``spec`` is written as ``stack_spec.yaml``; by default one is generated from
      the arguments. Pass ``spec={}`` to skip writing it.
    - ``search_dirs``: directories in which relative layer-file paths of the recipes are looked
      for (besides the current directory), e.g. the repository root when running from ``dev/``.
    - ``log``: where progress messages go (default ``print``; ``None`` for silence).
    - ``strain_limits``: maximum strain of each layer in **percent** (one value per
      layer, 0 = rigid; default: all rigid). A layer is strained only in the first
      search it takes part in, i.e. while it is still a single layer; blocks built in
      earlier rounds stay rigid. The strain mode comes from the search parameters.
    - ``workers``: processes for the searches of one step (they are independent);
      ``None`` or 0 = all CPU cores. Results are identical to ``workers=1``. Works in
      notebooks; in a script, call ``build_stack`` under ``if __name__ == "__main__":``.
    - ``resume=True`` continues an interrupted run in ``run_dir``: steps recorded in
      ``progress.yaml`` are not searched again. Refused if the job changed.
    - ``should_stop``: called before every search; returning True stops the run cleanly
      (finished steps are kept, ``status = "stopped"``; resume later).
    - ``progress_callback``: called after every search with
      ``{"round", "step", "done", "total"}``.
    - ``elastic``: optional per-layer elastic constants (:class:`~MLM.strain.Elastic`,
      a dict ``{"young": N/m, "poisson": ν}``, or ``None``). With constants for both layers
      of a strained pair the strain is shared to minimise elastic energy, and every
      structure whose layers all have constants gets ``strain_energy`` (meV/Å²).
    - ``index_format``: ``"csv"`` (default, human-readable; one YAML file per candidate) or
      ``"sqlite"`` (for very large runs: index and recipes are written to ``index.sqlite``
      as the run goes, ``find`` filters in SQL, and ``final`` is read from disk when used).
    - ``yaml_files``: also write one YAML file per candidate; default True for csv, False for
      sqlite (:func:`~MLM.index.export_recipes` writes them later for chosen structures).
    - ``symmetry``: ``"none"`` (default), ``"flip"`` or ``"flip+mirror"``: keep one stack of
      each set of stacks that are the same structure turned upside down (and mirrored), and
      search only what such a stack needs (:mod:`MLM.stack_symmetry`; ~4x less work for five
      layers). For identical, rigid layers of a square or hexagonal lattice that are
      themselves symmetric under these operations (graphene, hBN, MoS₂, ...), with the same
      search parameters at every interface.
    - ``max_atoms``: atom budget of the final stack. It becomes ``max_cell_area`` = budget /
      (atoms per Å² of all layers, :func:`stack_atoms_per_area`) in every round, which is valid
      because the final cell is a supercell of every block below it. With ``n_step`` set, every
      search then sizes its n range to find every cell within the budget. Exact for rigid
      stacks; a strained layer changes the atom count by about its strain.
    - Writes ``run_info.yaml`` (versions, git commit, timings; see :mod:`MLM.runinfo`).

    >>> root = MoireStructure.from_poscar("moire_structures/bto/bto_1-layer.vasp", "bto")
    >>> later = {2: {"degmin": 36.5, "degmax": 37.5, "nmin": -40, "nmax": 40}}
    >>> schedule = SearchSchedule(SearchParams(degmin=22, degmax=23), later)
    >>> result = build_stack([root] * 3, schedule, Filters(max_residual=1e-3), run_dir="runs/demo")   # doctest: +SKIP
    >>> print(result.summary())                                                                     # doctest: +SKIP
    """
    if max_candidates is not None:
        raise NotImplementedError(
            "max_candidates (a top-K cap per block) is intentionally not implemented yet: "
            "the current design explores the full landscape (DESIGN.md §8 #10, §10)."
        )
    schedule = schedule or SearchSchedule.notebook_defaults()
    filters = filters or Filters()
    say = log or (lambda message: None)
    for layer in layers:
        if not layer.is_root:
            raise ValueError(f"build_stack expects level-0 layers, got {layer!r}")

    strain_limits = _check_strain_limits(strain_limits, len(layers))
    elastic = _check_elastic(elastic, len(layers))
    plan = plan_rounds(len(layers))
    job_schedule = schedule  # as given: what stack_spec.yaml records
    if max_atoms is not None:
        if not (isinstance(max_atoms, (int, np.integer)) and max_atoms > 0):
            raise ValueError(f"max_atoms must be a positive integer, got {max_atoms!r}")
        schedule = schedule.with_max_cell_area(max_atoms / stack_atoms_per_area(layers, search_dirs))
    stack_symmetry = _stack_symmetry(symmetry, layers, plan, schedule, strain_limits)
    if dry_run:
        return _dry_run(layers, plan, schedule, run_dir, say, search_dirs, strain_limits, stack_symmetry)

    run_dir = Path(run_dir)
    store = RunStore(run_dir, index_format=index_format, yaml_files=yaml_files)
    job = job_to_spec_dict(run_dir.name, layers, job_schedule, filters, run_dir, strain_limits, elastic, max_atoms,
                           symmetry)
    progress = _Progress(run_dir, job)
    if resume:
        progress.load_for_resume()
        store.load_existing()
        say(f"resuming: {len(progress.completed)} step(s) already done")
    elif progress.path.exists():
        say(f"note: {run_dir} already holds a run; starting a new one (resume=True continues it)")
    if spec is None:
        spec = job
    if spec:
        with open(store.run_dir / SPEC_FILENAME, "w", encoding="utf-8") as handle:
            yaml.safe_dump(spec, handle, sort_keys=False)
    info = RunInfo(run_dir)
    info.start({"workers": _resolve_workers(workers), "resumed": bool(resume)})
    progress.write()

    # Round 0: the roots. ``blocks`` maps a span to its candidates that passed.
    blocks: dict[Span, Sequence[MoireStructure]] = {}
    for position, layer in enumerate(layers):
        store.add(layer, round_number=0, passed_filter=True)
        blocks[(position, position + 1)] = [layer]
    store.write_index()
    say(format_plan(plan))

    reports: list[StepReport] = []
    stopped = False
    for round_number, steps in enumerate(plan, start=1):
        new_blocks: dict[Span, Sequence[MoireStructure]] = {}
        for step in steps:
            params = schedule.params_for_step(round_number, step)
            report = StepReport(round_number, step, len(blocks[step.lower]),
                                None if step.is_carry else len(blocks[step.upper_span]),
                                cost_per_search=None if step.is_carry else params.estimated_cost())
            if step.is_carry:
                new_blocks[step.result] = blocks[step.lower]
                say(str(report))
                reports.append(report)
                continue
            is_last = step.result == (0, len(layers))  # its results are the final stacks
            lazy = is_last and store.streaming  # keep only their ids (read from disk when used)
            done = progress.lookup(round_number, step)
            if done is not None:  # resume: this step finished in an earlier session
                store.write_index()
                new_blocks[step.result] = (RecordList(run_dir, done["passed"]) if lazy
                                           else get_many(run_dir, done["passed"]))
                report.n_found, report.n_passed, report.seconds = done["found"], len(done["passed"]), done["seconds"]
                say(f"{report} [from the earlier session]")
                reports.append(report)
                continue
            limits = (_block_strain_limit(step.lower, strain_limits),
                      _block_strain_limit(step.upper_span, strain_limits))
            strain_note = f", strain ≤ {limits[0]:g}% / {limits[1]:g}% ({params.strain_mode})" if any(limits) else ""
            say(f"round {round_number}: {step}: {report.n_searches} searches, twist window "
                f"{params.degmin:g}–{params.degmax:g}°{strain_note} "
                f"(~{params.estimated_cost():.2e} lattice-point tests each)")
            started = time.perf_counter()
            def report_search(done_: int, total_: int, r: int = round_number, s: Step = step) -> None:
                _notify(progress_callback, r, s, done_, total_)

            outcome = _run_step(list(blocks[step.lower]), list(blocks[step.upper_span]), params, filters, store,
                                round_number, search_dirs, limits, workers, should_stop, report_search,
                                _elastic_for(step, elastic), keep_records=not lazy,
                                pruning=None if stack_symmetry is None else (step, stack_symmetry))
            store.write_index()  # keep the index current after every step
            if outcome is None:  # stopped by the caller
                stopped = True
                break
            passed_ids, passed, n_found = outcome
            report.n_found, report.n_passed = n_found, len(passed_ids)
            report.seconds = time.perf_counter() - started
            new_blocks[step.result] = RecordList(run_dir, passed_ids) if lazy else passed
            progress.mark_done(round_number, step, passed_ids, n_found, report.seconds)
            info.add_step({"round": round_number, "step": str(step), "searches": report.n_searches,
                           "found": n_found, "passed": len(passed), "seconds": round(report.seconds, 3)})
            say(str(report))
            reports.append(report)
        if stopped:
            break
        blocks = new_blocks

    store.close()
    if stopped:
        say("stopped; run again with resume=True to continue")
        info.finish("stopped")
        return StackResult(run_dir, plan, reports, [], dry_run=False, status="stopped")
    final = blocks[(0, len(layers))]
    info.finish("finished", final_candidates=len(final))
    return StackResult(run_dir, plan, reports, final, dry_run=False)


def _stack_symmetry(mode: str, layers: Sequence[MoireStructure], plan: list[list[Step]],
                    schedule: SearchSchedule, strain_limits: Sequence[float]) -> Optional[StackSymmetry]:
    """The flip/mirror pruning for ``build_stack(symmetry=mode)``, after checking it applies."""
    if mode not in SYMMETRY_MODES:
        raise ValueError(f"symmetry must be one of {SYMMETRY_MODES}, got {mode!r}")
    if mode == "none" or len(layers) < 2:
        return None

    def refuse(reason: str) -> ValueError:
        return ValueError(f"symmetry={mode!r} needs {reason}")

    if len({layer.id for layer in layers}) != 1:
        raise refuse("identical layers (the same POSCAR and material label)")
    if any(strain_limits):
        raise refuse("rigid layers (no strain limits)")
    order = lattice_rotation_order(layers[0].lattice_vectors)
    if order not in (4, 6):
        raise refuse(f"a square or hexagonal lattice (this one has {order}-fold rotation symmetry)")
    period = 360.0 / order
    merges = [(number, step) for number, steps in enumerate(plan, start=1) for step in steps if not step.is_carry]
    all_params = [schedule.params_for_step(number, step) for number, step in merges]
    params = all_params[0]
    if any(other != params for other in all_params[1:]):
        raise refuse("the same search parameters at every interface (a flipped stack swaps the interfaces)")
    if params.scanner != "fast":
        raise refuse("scanner='fast'")
    if params.merge_equivalent_twists != "none":
        raise refuse("merge_equivalent_twists='none'")
    if params.degmin < 0 or params.degmax > period:
        raise refuse(f"a twist window inside 0–{period:g}° (got {params.degmin:g}–{params.degmax:g}°)")
    mirror = mode == "flip+mirror"
    if mirror:
        twists = params.twists_in_window()
        if params.twists is not None:
            symmetric = all(np.isclose(twists, period - twist, atol=1e-6).any() for twist in twists)
        else:
            symmetric = abs(params.degmin + params.degmax - period) <= params.degstep
        if not symmetric:
            raise refuse(f"twists that are symmetric about {period / 2:g}° (t and {period:g}° − t)")
    smallest_mode = params.n_step is not None and params.max_cell_area is None
    margin = 0.0 if params.twists is not None else 2 * params.cluster_tol + params.degstep
    # A narrowed twist window changes nothing found at the twists it keeps, except where a search
    # stops at the smallest cell found (adaptive n range without a budget): no windows there.
    return StackSymmetry.for_plan(plan, len(layers), period, mirror, windows=not smallest_mode, margin=margin)


class _TwistsOnly:
    """What :meth:`StackSymmetry.keep_block` reads of a block: its interface twists."""

    def __init__(self, twists: list[float]) -> None:
        self.interface_twists = twists


def _predicted_bilayers(lower: MoireStructure, upper: MoireStructure, params: SearchParams, step: Step,
                        search_dirs: Sequence[PathLike], strained: bool,
                        symmetry: Optional[StackSymmetry]) -> Optional[int]:
    """The number of bilayers a round-1 search finds, in closed form, or None if unknown.

    Known for two identical rigid hexagonal (good angles 60°/120°) or square (90°) layers
    searched at exact ``twists`` with an atom budget and an adaptive n range (so the search is
    complete): one bilayer per twist whose shared cell (:func:`~MLM.commensurate.twist_cells`)
    fits the budget, less those the flip/mirror pruning drops.
    """
    from MLM.commensurate import twist_cells

    if (strained or params.twists is None or params.max_cell_area is None or params.n_step is None
            or params.keep_supercells or not params.dedupe or params.merge_equivalent_twists != "none"
            or params.scanner != "fast"):
        return None
    exact = _exact_lattices(lower, upper, search_dirs)
    if exact is None or not (lower.is_root and upper.is_root):
        return None
    root = exact[0]
    kind = "square" if root.cross == 0 else "hexagonal"
    if not cells_have_equal_sides(lower, upper, params):  # rhombic (hexagonal) / square cells only
        return None
    cell_area = abs(np.linalg.det(np.array(root.basis)))
    max_cells = params.max_cell_area * (1 + 1e-9) / cell_area
    window = params.twists_in_window()
    cells = twist_cells(kind, max_cells, float(window.min()) - 1e-6, float(window.max()) + 1e-6) if len(window) else {}
    fitting = [twist for twist in window.tolist() if round(twist, 9) in cells]
    if symmetry is not None:
        fitting = [twist for twist in fitting if symmetry.keep_block(_TwistsOnly([twist]), step.result)]  # type: ignore[arg-type]
    return len(fitting)


def _notify(callback: Optional[Callable[[dict[str, Any]], None]], round_number: int, step: Step,
            done: int, total: int) -> None:
    """Forward search progress to the caller (e.g. a GUI progress bar)."""
    if callback is not None:
        callback({"round": round_number, "step": str(step), "done": done, "total": total})


def _resolve_workers(workers: Optional[int]) -> int:
    """``None``/0 → all CPU cores; otherwise the given number (at least 1)."""
    if not workers:
        return os.cpu_count() or 1
    return max(1, int(workers))


#: Name of the file that records finished steps (used by ``resume=True``).
PROGRESS_FILENAME = "progress.yaml"


class _Progress:
    """Finished steps of a run, so that an interrupted run can be resumed.

    ``progress.yaml`` holds the job (to refuse resuming a *different* job in the same
    directory) and, for every finished step, the ids that passed the filters.
    """

    def __init__(self, run_dir: Path, job: dict[str, Any]) -> None:
        self.path = Path(run_dir) / PROGRESS_FILENAME
        self.job = _comparable_job(job)
        self.completed: list[dict[str, Any]] = []

    def load_for_resume(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(f"cannot resume: no {PROGRESS_FILENAME} in {self.path.parent}")
        with open(self.path, "r", encoding="utf-8") as handle:
            saved = yaml.safe_load(handle) or {}
        if _comparable_job(saved.get("job", {})) != self.job:
            raise ValueError(f"cannot resume: {self.path.parent} holds a different job "
                             "(layers, search parameters or filters changed); use another run_dir")
        self.completed = list(saved.get("completed", []))

    def lookup(self, round_number: int, step: Step) -> Optional[dict[str, Any]]:
        for entry in self.completed:
            if entry["round"] == round_number and entry["step"] == str(step):
                return entry
        return None

    def mark_done(self, round_number: int, step: Step, passed_ids: list[str], found: int, seconds: float) -> None:
        self.completed.append({"round": round_number, "step": str(step), "passed": passed_ids,
                               "found": found, "seconds": round(seconds, 3)})
        self.write()

    def write(self) -> None:
        with open(self.path, "w", encoding="utf-8") as handle:
            # C dumper if available: a large run lists hundreds of thousands of passed ids
            yaml.dump({"job": self.job, "completed": self.completed}, handle, sort_keys=False,
                      Dumper=getattr(yaml, "CSafeDumper", yaml.SafeDumper))


def _comparable_job(job: dict[str, Any]) -> dict[str, Any]:
    """The parts of a job that decide its results (not its name or output directory)."""
    return yaml.safe_load(yaml.safe_dump({key: value for key, value in job.items()
                                          if key not in ("name", "output_dir")}))


def _check_elastic(elastic: Optional[Sequence[Any]], n_layers: int) -> Optional[list[Optional[Elastic]]]:
    """Per-layer elastic constants as :class:`Elastic` objects (``None`` = not given)."""
    if elastic is None:
        return None
    values = list(elastic)
    if len(values) != n_layers:
        raise ValueError(f"elastic needs one entry per layer ({n_layers}), got {len(values)}")
    return [value if value is None or isinstance(value, Elastic) else Elastic(**value) for value in values]


def _elastic_for(step: Step, elastic: Optional[list[Optional[Elastic]]]) -> Optional[list[Optional[Elastic]]]:
    """Elastic constants of the layers of the block a step produces."""
    if elastic is None:
        return None
    start, stop = step.result
    return elastic[start:stop]


def _check_strain_limits(strain_limits: Optional[Sequence[float]], n_layers: int) -> list[float]:
    """Validate per-layer strain limits (percent); ``None`` means all layers rigid."""
    if strain_limits is None:
        return [0.0] * n_layers
    limits = [float(limit) for limit in strain_limits]
    if len(limits) != n_layers:
        raise ValueError(f"strain_limits needs one value per layer ({n_layers}), got {len(limits)}")
    if any(limit < 0 for limit in limits):
        raise ValueError(f"strain limits must be >= 0 (percent), got {limits}")
    return limits


def _block_strain_limit(span: Span, strain_limits: Sequence[float]) -> float:
    """Strain limit (percent) of a block: its layer's limit if it is a single layer, else 0."""
    first, stop = span
    return strain_limits[first] if stop - first == 1 else 0.0


#: What every search of a step shares (params, search_dirs, strain limits, elastic constants).
#: Worker processes receive it once, through the pool initializer, instead of with every task:
#: with exact twists the params alone are ~3 kB, and a step can have 10^5 tasks.
#: Searches per worker task (at most). A search can take well under a millisecond, so one
#: task per search spent most of the time sending tasks and results between processes.
MAX_SEARCHES_PER_TASK = 2000

#: Tasks per worker (at least, if there are enough searches): small enough tasks keep all
#: workers busy to the end, and the progress bar and Stop responsive.
TASKS_PER_WORKER = 8

#: The upper blocks are sent to every worker once if they pickle to at most this many
#: bytes (in practice always: they are few, or single layers); otherwise each task carries
#: the ones it needs.
SHARED_UPPERS_BYTES = 16_000_000

#: (params, search_dirs, strain_limits, layer_elastic, pruning, the run directory's search dirs
#: (for the index rows), (YAML wanted, JSON wanted), shared uppers or None): set once per worker
#: process by :func:`_init_worker`.
_STEP_CONTEXT: tuple[Any, ...] = ()

#: One task: lower blocks, their upper blocks (None = the shared ones) and the slice of
#: uppers that each lower is searched with.
_Task = tuple[list[MoireStructure], Optional[list[MoireStructure]], int, int]


def _init_worker(context_file: str) -> None:
    """Load the step context, written once by the main process.

    It is passed as a file, not as an argument: a spawned worker reads its start-up data
    only while importing MLM (~0.5 s), and data larger than the pipe buffer (64 kB) made
    the main process wait for each worker in turn, so 18 workers took ~12 s to start.
    """
    global _STEP_CONTEXT
    with open(context_file, "rb") as handle:
        _STEP_CONTEXT = pickle.load(handle)


#: (step, flip/mirror pruning) of a step searched with ``symmetry``; None: no pruning.
_Pruning = Optional[tuple[Step, StackSymmetry]]


def _search_one(lower: MoireStructure, upper: MoireStructure, params: SearchParams,
                search_dirs: Sequence[PathLike], strain_limits: tuple[float, float],
                layer_elastic: Optional[Sequence[Optional[Elastic]]], pruning: _Pruning) -> list[MoireStructure]:
    """One search of a step, with the flip/mirror pruning if any: skipped if a condition
    on the two blocks fails, its twist window narrowed, and only blocks that can be part
    of a representative stack kept (:mod:`MLM.stack_symmetry`)."""
    if pruning is None:
        return find_candidates(lower, upper, params, search_dirs, strain_limits, layer_elastic)
    step, symmetry = pruning
    window = symmetry.search_window(step, lower, upper)
    if window is None:
        return []
    if np.isinf(window[0]) and np.isinf(window[1]):
        window_or_none = None
    else:
        window_or_none = window
    found = find_candidates(lower, upper, params, search_dirs, strain_limits, layer_elastic, window_or_none)
    return [record for record in found if symmetry.keep_block(record, step.result)]


#: A candidate with its YAML text, index row and JSON text (None: made by the store if needed).
_Prepared = tuple[MoireStructure, Optional[str], Optional[dict[str, Any]], Optional[str]]


def _search_task(task: _Task) -> list[list[_Prepared]]:
    """The searches of one task, lower-major; a top-level function so that worker processes can run it.

    Every candidate comes with its index row and the recipe text the store needs (YAML for
    files, JSON for ``index.sqlite``), so the main process only writes: formatting them took
    most of its time and kept the workers waiting.
    """
    *search_context, store_dirs, (want_yaml, want_json), shared_uppers = _STEP_CONTEXT
    lowers, uppers, start, stop = task
    uppers = shared_uppers[start:stop] if uppers is None else uppers
    return [[(candidate, candidate.to_yaml_text() if want_yaml else None, prepare_row(candidate, store_dirs),
              candidate.to_json_text() if want_json else None)
             for candidate in _search_one(lower, upper, *search_context)]
            for lower in lowers for upper in uppers]


def _make_tasks(lowers: list[MoireStructure], uppers: list[MoireStructure], n_workers: int,
                share_uppers: bool) -> list[_Task]:
    """Split the lower x upper searches (lower-major) into tasks, keeping that order.

    A task is either several lowers with all uppers, or one lower with a slice of the
    uppers, so the concatenated results are in the same order as the serial loop.
    """
    n_searches = len(lowers) * len(uppers)
    size = max(1, min(MAX_SEARCHES_PER_TASK, n_searches // (n_workers * TASKS_PER_WORKER)))
    tasks: list[_Task] = []
    if size >= len(uppers):  # several lowers per task, every upper
        per_task = size // len(uppers)
        for i in range(0, len(lowers), per_task):
            tasks.append((lowers[i:i + per_task], None if share_uppers else uppers, 0, len(uppers)))
        return tasks
    n_slices = math.ceil(len(uppers) / size)  # one lower per task, uppers in equal slices
    bounds = [round(k * len(uppers) / n_slices) for k in range(n_slices + 1)]
    for lower in lowers:
        for start, stop in zip(bounds[:-1], bounds[1:]):
            tasks.append(([lower], None if share_uppers else uppers[start:stop], start, stop))
    return tasks


def _run_step(
    lowers: list[MoireStructure],
    uppers: list[MoireStructure],
    params: SearchParams,
    filters: Filters,
    store: RunStore,
    round_number: int,
    search_dirs: Sequence[PathLike],
    strain_limits: tuple[float, float] = (0.0, 0.0),
    workers: Optional[int] = 1,
    should_stop: Optional[Callable[[], bool]] = None,
    on_search_done: Optional[Callable[[int, int], None]] = None,
    layer_elastic: Optional[Sequence[Optional[Elastic]]] = None,
    keep_records: bool = True,
    pruning: _Pruning = None,
) -> Optional[tuple[list[str], list[MoireStructure], int]]:
    """All lower x upper searches of one step; store everything, return the passing ones.

    Searches run in ``workers`` processes when there are several; candidates are always
    stored in the same (lower, upper) order, so results do not depend on ``workers``.
    Returns (ids that passed, their records — empty unless ``keep_records`` —, number
    found), or ``None`` if ``should_stop()`` ended the step early. ``pruning``: the
    flip/mirror pruning of the step (:func:`_search_one`).
    """
    context = (params, tuple(search_dirs), strain_limits, layer_elastic, pruning)
    n_searches = len(lowers) * len(uppers)
    n_workers = min(_resolve_workers(workers), n_searches)

    def results():
        if n_workers <= 1:
            for lower in lowers:
                for upper in uppers:
                    if should_stop is not None and should_stop():
                        return
                    yield [(candidate, None, None, None) for candidate in _search_one(lower, upper, *context)]
            return
        share_uppers = len(pickle.dumps(uppers)) <= SHARED_UPPERS_BYTES
        tasks = _make_tasks(lowers, uppers, n_workers, share_uppers)
        handle, context_file = tempfile.mkstemp(prefix="mlm_step_", suffix=".pickle")
        try:
            with os.fdopen(handle, "wb") as stream:
                wanted = (bool(store.yaml_files), store.streaming)
                pickle.dump(context + (store._search_dirs(), wanted, uppers if share_uppers else None), stream)
            yield from _pooled_results(tasks, n_workers, context_file)
        finally:
            os.unlink(context_file)

    def _pooled_results(tasks: list[_Task], n_workers: int, context_file: str):
        # "spawn", not "fork": forking after polars/numpy have started their thread pools
        # can deadlock. Spawned workers import MLM afresh (~1 s start-up each).
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init_worker, initargs=(context_file,)) as pool:
            futures: list[Optional[Future]] = [pool.submit(_search_task, task) for task in tasks]
            for position in range(len(futures)):  # in submission order: deterministic output
                if should_stop is not None and should_stop():
                    for pending in futures:
                        if pending is not None:
                            pending.cancel()
                    return
                future = futures[position]
                futures[position] = None  # a finished future keeps its results: let them go once stored
                assert future is not None
                try:
                    yield from future.result()
                except BrokenProcessPool as error:
                    raise RuntimeError(
                        "parallel search workers could not start. In a Python script, put the "
                        "code that calls build_stack under `if __name__ == \"__main__\":` (needed by "
                        "multiprocessing); scripts piped through stdin cannot use workers. "
                        "Or use workers=1."
                    ) from error

    passed: dict[str, Optional[MoireStructure]] = {}  # keyed by id: identical recipes count once
    n_found = 0
    n_done = 0
    for candidates in results():
        for candidate, yaml_text, row, json_text in candidates:
            ok = filters.passes(candidate)
            store.add(candidate, round_number=round_number, passed_filter=ok, yaml_text=yaml_text, row=row,
                      json_text=json_text)
            n_found += 1
            if ok:
                passed.setdefault(candidate.id, candidate if keep_records else None)
        n_done += 1
        if on_search_done is not None:
            on_search_done(n_done, n_searches)
    if n_done < n_searches:
        return None
    records = [record for record in passed.values() if record is not None]
    return list(passed), records, n_found


def _dry_run(
    layers: Sequence[MoireStructure],
    plan: list[list[Step]],
    schedule: SearchSchedule,
    run_dir: PathLike,
    say: Callable[[str], None],
    search_dirs: Sequence[PathLike] = (),
    strain_limits: Sequence[float] = (),
    symmetry: Optional[StackSymmetry] = None,
) -> StackResult:
    """Describe the work without searching. Round 1 has 1 x 1 searches; its results — and so
    the searches of round 2 — are known exactly where :func:`_predicted_bilayers` applies."""
    reports = []
    known: dict[Span, Optional[int]] = {(i, i + 1): 1 for i in range(len(layers))}
    for round_number, steps in enumerate(plan, start=1):
        next_known: dict[Span, Optional[int]] = {}
        for step in steps:
            params = schedule.params_for_step(round_number, step)
            report = StepReport(round_number, step, known[step.lower],
                                None if step.is_carry else known[step.upper_span],
                                cost_per_search=None if step.is_carry else params.estimated_cost())
            # After a search the candidate count is unknown (except bilayers of identical layers);
            # a carried block keeps its count.
            if step.is_carry:
                next_known[step.result] = known[step.lower]
            else:
                predicted = None
                if round_number == 1:
                    limits = [strain_limits[i] if strain_limits else 0.0 for i in range(step.lower[0], step.result[1])]
                    predicted = _predicted_bilayers(layers[step.lower[0]], layers[step.upper_span[0]], params,
                                                    step, search_dirs, any(limits), symmetry)
                report.n_predicted = predicted
                next_known[step.result] = predicted
            reports.append(report)
        known = next_known
    result = StackResult(Path(run_dir), plan, reports, final=[], dry_run=True)
    say(result.summary())
    return result
