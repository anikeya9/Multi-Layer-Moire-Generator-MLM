"""Exact commensurate twists in closed form (no scan).

For two layers with the *same* lattice twisted about a common atom, the twists at which
they share a cell are known exactly. Searching only these twists (``SearchParams.twists``)
gives the same structures as a fine twist grid, many times faster and with residuals at
machine precision. Every interface of a stack of identical layers joins two such layers,
so the bilayer twists are the candidates for every round.

Hexagonal lattice (Lopes dos Santos, Peres & Castro Neto, PRL 99, 256802 (2007);
Shallcross, Sharma & Pankratov, PRL 101, 056803 (2008)): for coprime integers 0 < m < n,

    cos θ = (n² + 4nm + m²) / (2S),   sin θ = √3 (n² − m²) / (2S),   S = n² + nm + m²,

and the shared cell holds S primitive cells, or S/3 if 3 divides n − m. θ and 60° − θ
(the mirror image) are both commensurate.

Square lattice (the same argument with Gaussian integers z = m + i·n, rotation z/z̄): for
coprime integers 0 < n < m,

    cos θ = (m² − n²)/S,   sin θ = 2mn/S,   S = m² + n²,

and the shared cell holds S primitive cells, or S/2 if m and n are both odd. θ and 90° − θ
are both commensurate.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np


def twist_cells(lattice: str, max_cells: float, degmin: float = 0.0,
                degmax: Optional[float] = None) -> dict[float, int]:
    """{twist (deg, 9 decimals): primitive cells per layer of the shared cell} for two
    identical ``"hexagonal"`` or ``"square"`` layers, every twist in ``[degmin, degmax)``
    (default: up to 60° / 90°) with at most ``max_cells`` cells.

    >>> sorted(twist_cells("hexagonal", 13).items())   # 21.79° and 38.21°: 7 cells; 27.80° and 32.20°: 13
    [(21.786789298, 7), (27.795772496, 13), (32.204227504, 13), (38.213210702, 7)]
    """
    if lattice == "hexagonal":
        period, top = 60.0, int(math.sqrt(3 * max_cells)) + 3  # S <= 3·cells, S > m², S > (n − m)²
        pairs = ((m, n) for m in range(1, top) for n in range(m + 1, m + top))
    elif lattice == "square":
        period, top = 90.0, int(math.sqrt(2 * max_cells)) + 2  # S <= 2·cells and S > m²
        pairs = ((n, m) for m in range(2, top) for n in range(1, m))
    else:
        raise ValueError(f"lattice must be 'hexagonal' or 'square', got {lattice!r}")
    high = period if degmax is None else degmax
    found: dict[float, int] = {}
    for small, large in pairs:
        if math.gcd(small, large) != 1:
            continue
        if lattice == "hexagonal":
            m, n = small, large
            size = n * n + n * m + m * m
            cells = size // 3 if (n - m) % 3 == 0 else size
            theta = math.degrees(math.atan2(math.sqrt(3) * (n * n - m * m), n * n + 4 * n * m + m * m))
        else:
            n, m = small, large
            size = m * m + n * n
            cells = size // 2 if (m % 2 == 1 and n % 2 == 1) else size
            theta = math.degrees(math.atan2(2 * m * n, m * m - n * n))
        if cells > max_cells:
            continue
        for twist in (theta, period - theta):
            if degmin <= twist < high:
                key = round(twist, 9)  # different (m, n) can give the same twist
                found[key] = min(cells, found.get(key, cells))
    return found


def hexagonal_twists(max_cells: float, degmin: float = 0.0, degmax: float = 60.0) -> np.ndarray:
    """Every twist (deg, in ``[degmin, degmax)``) at which two identical hexagonal layers
    share a cell of at most ``max_cells`` primitive cells (per layer), sorted.

    Agrees with a 0.001° grid search exactly (138 twists in 0.5–59.5° up to 500 cells per
    layer, 274 up to 1000, i.e. 5-layer graphene budgets of 5 000 and 10 000 atoms).

    >>> [round(t, 2) for t in hexagonal_twists(13).tolist()]
    [21.79, 27.8, 32.2, 38.21]
    >>> len(hexagonal_twists(500, 0.5, 59.5)), len(hexagonal_twists(1000, 0.5, 59.5))
    (138, 274)
    """
    return np.array(sorted(twist_cells("hexagonal", max_cells, degmin, degmax)))


def square_twists(max_cells: float, degmin: float = 0.0, degmax: float = 90.0) -> np.ndarray:
    """Every twist (deg, in ``[degmin, degmax)``) at which two identical square layers share
    a cell of at most ``max_cells`` primitive cells (per layer), sorted.

    >>> [round(t, 2) for t in square_twists(13).tolist()]
    [22.62, 36.87, 53.13, 67.38]
    >>> len(square_twists(200, 0.5, 89.5))  # = a 0.001° grid search of a BTO bilayer
    64
    """
    return np.array(sorted(twist_cells("square", max_cells, degmin, degmax)))
