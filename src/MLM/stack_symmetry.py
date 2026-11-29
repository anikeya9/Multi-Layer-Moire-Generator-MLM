"""Flipped and mirrored stacks: search only one structure of each kind.

A stack of N identical layers is described by its interface twists t_1 … t_{N-1} (layer k
to k+1). Two operations give the same structure seen differently:

- **flip** (turn the stack upside down): the twists in reverse order, t_{N-k};
- **mirror** (a vertical mirror plane): every twist t -> P − t, with P = 360°/(rotation
  order of the lattice), e.g. 60° for graphene.

So up to four twist sequences — s, flip(s), mirror(s), flip(mirror(s)) — are one
structure (for layers that are themselves symmetric under these operations: graphene,
hBN, MoS₂ and most simple layers are; a polar layer is not under a flip). With
``symmetry="flip"`` or ``"flip+mirror"`` the search keeps one *representative* of each:
the sequence that is smallest when the twists are compared in a fixed order (the *key
order*), and it prunes the tournament on the way with conditions every representative
meets, so most of the other sequences are never searched:

- the key order starts with an interface p whose flip partner q = N − p is set early in
  the tournament (for 5 layers: p = 3, q = 2, both known after round 2);
- a representative has t_p ≤ P/2 (mirror), t_p ≤ t_q (flip) and t_p ≤ P − t_q (both),
  each up to a small tolerance (ties are kept);
- a condition on twists of blocks already built skips a search; one on the twist being
  searched narrows its twist window; a block that breaks a condition is not kept;
- the last step keeps only stacks whose twists are the representative of their kind
  (:func:`is_representative`), which makes the result exact whatever the pruning.

For five-layer graphene this halves the upper blocks of round 2 and its twist window,
i.e. ~4x fewer lattice-point tests, and stores ~3.6x fewer stacks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Sequence

if TYPE_CHECKING:  # pragma: no cover
    from MLM.search import Step
    from MLM.structure import MoireStructure

#: Allowed values of ``build_stack(symmetry=...)``.
SYMMETRY_MODES = ("none", "flip", "flip+mirror")

#: Twists closer than this (deg) count as equal when comparing sequences.
TWIST_TOL = 1e-6


def interface_twists(record: "MoireStructure", period: float) -> list[float]:
    """The interface twists of a block, each reduced to [0, period)."""
    twists = []
    for twist in record.interface_twists:
        reduced = twist % period
        if reduced > period - TWIST_TOL:
            reduced = 0.0
        twists.append(reduced)
    return twists


def _mirrored(twist: float, period: float) -> float:
    image = (period - twist) % period
    return 0.0 if image > period - TWIST_TOL else image


def images(twists: Sequence[float], period: float, mirror: bool) -> list[list[float]]:
    """The twist sequences of the same structure: flipped, and (``mirror``) mirrored."""
    out = [list(twists), list(twists)[::-1]]
    if mirror:
        out += [[_mirrored(t, period) for t in sequence] for sequence in out]
    return out


def _not_after(a: Sequence[float], b: Sequence[float], tol: float) -> bool:
    """a <= b, compared element by element (differences below ``tol`` count as equal)."""
    for x, y in zip(a, b):
        if x < y - tol:
            return True
        if x > y + tol:
            return False
    return True


def is_representative(twists: Sequence[float], period: float, mirror: bool, key_order: Sequence[int],
                      tol: float = TWIST_TOL) -> bool:
    """True if ``twists`` (interfaces 1..N-1) is the representative of its structure: not
    larger than any of its :func:`images` in ``key_order`` (1-based interfaces).

    >>> is_representative([10.0, 20.0, 30.0], 60.0, False, [1, 2, 3])
    True
    >>> is_representative([30.0, 20.0, 10.0], 60.0, False, [1, 2, 3])   # its flip comes first
    False
    """
    def key(sequence: Sequence[float]) -> list[float]:
        return [sequence[k - 1] for k in key_order]

    own = key(twists)
    return all(_not_after(own, key(image), tol) for image in images(twists, period, mirror))


def deciding_rounds(plan: Sequence[Sequence["Step"]]) -> dict[int, int]:
    """For every interface (1-based), the round whose search sets its twist."""
    rounds = {}
    for number, steps in enumerate(plan, start=1):
        for step in steps:
            if step.interface is not None:
                rounds[step.interface] = number
    return rounds


@dataclass(frozen=True)
class StackSymmetry:
    """The flip/mirror pruning of one run (see the module docstring); picklable, so that
    search workers can apply it."""

    n_layers: int
    period: float
    mirror: bool
    key_order: tuple[int, ...]
    windows: bool = True  # narrow twist windows (off where the twists found depend on the window)
    margin: float = 0.0  # extra width of a narrowed window (deg), so grid clusters at its edge stay whole
    tol: float = TWIST_TOL

    @classmethod
    def for_plan(cls, plan: Sequence[Sequence["Step"]], n_layers: int, period: float, mirror: bool,
                 windows: bool = True, margin: float = 0.0, tol: float = TWIST_TOL) -> "StackSymmetry":
        """Choose the key order: first the interface p whose flip partner N − p is set
        earliest (then: p itself set earliest), then the others in the order they are set."""
        rounds = deciding_rounds(plan)
        interfaces = sorted(rounds)
        partner = {k: n_layers - k for k in interfaces}
        first = min(interfaces, key=lambda k: (max(rounds[k], rounds[partner[k]]), rounds[k], k))
        rest = sorted((k for k in interfaces if k != first), key=lambda k: (rounds[k], k))
        return cls(n_layers, period, mirror, (first, *rest), windows, margin, tol)

    @property
    def first(self) -> int:
        return self.key_order[0]

    @property
    def partner(self) -> int:
        return self.n_layers - self.first

    def _bounds(self, known: dict[int, float]) -> Optional[bool]:
        """False if the known twists break a condition on the first key twist, else True."""
        p, q, period, tol = self.first, self.partner, self.period, self.tol
        if p in known and self.mirror and known[p] > period / 2 + tol:
            return False
        if p in known and q in known and p != q:
            if known[p] > known[q] + tol:  # flip
                return False
            if self.mirror and known[p] > period - known[q] + tol:  # flip + mirror
                return False
        return True

    def keep_block(self, record: "MoireStructure", span: tuple[int, int]) -> bool:
        """Whether a block built by the search can be part of a representative stack (the
        whole stack: whether it is the representative)."""
        twists = interface_twists(record, self.period)
        if span == (0, self.n_layers):
            return is_representative(twists, self.period, self.mirror, self.key_order, self.tol)
        known = {span[0] + 1 + i: twist for i, twist in enumerate(twists)}  # interfaces inside the block
        return bool(self._bounds(known))

    def search_window(self, step: "Step", lower: "MoireStructure",
                      upper: "MoireStructure") -> Optional[tuple[float, float]]:
        """The twist window of one search, or None to skip it (a condition on twists of the
        two blocks already fails). (−inf, inf) = no narrowing."""
        known = {step.lower[0] + 1 + i: t for i, t in enumerate(interface_twists(lower, self.period))}
        known.update({step.upper_span[0] + 1 + i: t for i, t in enumerate(interface_twists(upper, self.period))})
        if not self._bounds(known):
            return None
        low, high = float("-inf"), float("inf")
        if not self.windows:
            return low, high
        junction, p, q, period, tol = step.interface, self.first, self.partner, self.period, self.tol
        if junction == p:
            if self.mirror:
                high = min(high, period / 2 + tol)
            if q in known:
                high = min(high, known[q] + tol)
                if self.mirror:
                    high = min(high, period - known[q] + tol)
        elif junction == q and p in known:
            low = max(low, known[p] - tol)
            if self.mirror:
                high = min(high, period - known[p] + tol)
        if low == float("-inf") and high == float("inf"):
            return low, high
        return low - self.margin, high + self.margin


#: Decimals of the twists compared by :func:`class_key` / :func:`class_size`. Exact twists
#: (:mod:`MLM.commensurate`) and grid twists have at most 9; the same twist computed two ways
#: differs by ~1e-14, far from where rounding to 9 decimals changes (rounding to 6 split a
#: class: 17.4505345° is on a 6-decimal boundary).
KEY_DIGITS = 9


def class_key(twists: Sequence[float], period: float, mirror: bool, digits: int = KEY_DIGITS) -> tuple[float, ...]:
    """The same for every twist sequence of one structure (its smallest image, rounded).

    >>> class_key([10.0, 20.0], 60.0, True) == class_key([40.0, 50.0], 60.0, True)  # flipped + mirrored
    True
    """
    return min(tuple(round(t, digits) + 0.0 for t in image) for image in images(twists, period, mirror))


def class_size(twists: Sequence[float], period: float, mirror: bool, digits: int = KEY_DIGITS) -> int:
    """How many different stacks (twist sequences) are this structure: 1, 2 or 4.

    >>> class_size([10.0, 20.0, 10.0], 60.0, False), class_size([10.0, 20.0, 30.0], 60.0, True)
    (1, 4)
    """
    return len({tuple(round(t, digits) + 0.0 for t in image) for image in images(twists, period, mirror)})
