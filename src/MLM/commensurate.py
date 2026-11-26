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
"""

from __future__ import annotations

import math

import numpy as np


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
    twists = set()
    top = int(math.sqrt(3 * max_cells)) + 3  # S <= 3·cells, and S > m², S > (n − m)²: bounds m and n − m
    for m in range(1, top):
        for n in range(m + 1, m + top):
            if math.gcd(m, n) != 1:
                continue
            size = n * n + n * m + m * m
            cells = size // 3 if (n - m) % 3 == 0 else size
            if cells > max_cells:
                continue
            theta = math.degrees(math.atan2(math.sqrt(3) * (n * n - m * m), n * n + 4 * n * m + m * m))
            for twist in (theta, 60.0 - theta):
                if degmin <= twist < degmax:
                    twists.add(round(twist, 9))  # different (m, n) can give the same twist
    return np.array(sorted(twists))
