"""Layers from OPTIMADE databases (Materials Cloud MC2D, 2DMatpedia, ...).

`OPTIMADE <https://www.optimade.org>`_ is the common REST API of most materials databases.
Two of them hold *monolayers* — what MLM stacks — with the non-periodic direction marked
(``dimension_types = [1, 1, 0]``):

- ``mc2d``: Materials Cloud two-dimensional crystals (exfoliable layers of known bulk crystals);
- ``2dmatpedia``: 2DMatpedia (top-down and bottom-up generated 2D materials).

Any other OPTIMADE base URL works too; bulk (3D) entries are refused, since MLM needs a layer.

>>> entries = search("mc2d", formula="MoS2")                                  # doctest: +SKIP
>>> path = write_layer(entries[0], "moire_structures/mos2/mos2_mc2d.vasp")    # doctest: +SKIP
>>> layer = MoireStructure.from_poscar(path, "mos2")                          # doctest: +SKIP

The POSCAR is ready for MLM: a and b in the xy plane (a along x), c along z, the layer in the
middle of c; its first line records where it came from (database, entry id, URL).
"""

from __future__ import annotations

import json
import math
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from MLM.structure import PathLike

#: OPTIMADE base URLs of databases of monolayers.
PROVIDERS = {
    "mc2d": "https://optimade.materialscloud.org/main/mc2d",
    "2dmatpedia": "http://optimade.2dmatpedia.org",
}

#: Attributes requested from the database (all that a layer needs).
FIELDS = ("chemical_formula_reduced", "lattice_vectors", "cartesian_site_positions", "species_at_sites",
          "species", "dimension_types", "nsites")


@dataclass
class Entry:
    """One structure of an OPTIMADE database."""

    provider: str  # short name or base URL
    id: str
    attributes: dict[str, Any]
    url: str  # where it can be fetched again

    @property
    def formula(self) -> str:
        return str(self.attributes.get("chemical_formula_reduced", "?"))

    @property
    def is_layer(self) -> bool:
        """True if exactly one direction is non-periodic (a monolayer)."""
        return list(self.attributes.get("dimension_types") or []).count(0) == 1

    def __str__(self) -> str:
        cell = np.asarray(self.attributes.get("lattice_vectors"), dtype=float)
        lengths = " x ".join(f"{np.linalg.norm(v):.3f}" for v in cell[:3]) if cell.shape == (3, 3) else "?"
        kind = "layer" if self.is_layer else "not a layer"
        atoms = self.attributes.get("nsites", "?")
        return f"{self.provider}:{self.id}  {self.formula}  {atoms} atoms  cell {lengths} Å  ({kind})"


def base_url(provider: str) -> str:
    """The base URL of a short provider name (:data:`PROVIDERS`), or ``provider`` if it is a URL."""
    if provider in PROVIDERS:
        return PROVIDERS[provider]
    if provider.startswith(("http://", "https://")):
        return provider.rstrip("/")
    raise ValueError(f"unknown provider {provider!r}: use one of {sorted(PROVIDERS)} or an OPTIMADE base URL")


def _get(url: str, timeout: float) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310 (http(s) URLs only)
        return json.loads(response.read().decode("utf-8"))


def optimade_formula(formula: str) -> str:
    """A formula as OPTIMADE's ``chemical_formula_reduced`` writes it: elements in alphabetical
    order, counts divided by their greatest common divisor, 1 left out.

    >>> optimade_formula("WSe2"), optimade_formula("MoS2"), optimade_formula("B2N2"), optimade_formula("C")
    ('Se2W', 'MoS2', 'BN', 'C')
    """
    parts = re.findall(r"([A-Z][a-z]?)(\d*)", formula)
    if not parts or "".join(symbol + count for symbol, count in parts) != formula.replace(" ", ""):
        raise ValueError(f"cannot read the formula {formula!r} (write it like MoS2 or WSe2)")
    counts: dict[str, int] = {}
    for symbol, count in parts:
        counts[symbol] = counts.get(symbol, 0) + (int(count) if count else 1)
    divisor = math.gcd(*counts.values())
    return "".join(symbol + (str(n // divisor) if n // divisor != 1 else "") for symbol, n in sorted(counts.items()))


def search(provider: str, formula: Optional[str] = None, filter: Optional[str] = None, limit: int = 20,
           timeout: float = 60.0) -> list[Entry]:
    """Structures of ``provider`` matching ``formula`` (any order, e.g. ``"WSe2"``; see
    :func:`optimade_formula`) and/or an OPTIMADE ``filter`` (e.g.
    ``'elements HAS ALL "Mo","S" AND nelements=2'``), at most ``limit``."""
    conditions = []
    if formula:
        conditions.append(f'chemical_formula_reduced="{optimade_formula(formula)}"')
    if filter:
        conditions.append(f"({filter})")
    if not conditions:
        raise ValueError("give a formula and/or a filter")
    root = base_url(provider)
    query = urllib.parse.urlencode({"filter": " AND ".join(conditions), "page_limit": int(limit),
                                    "response_fields": ",".join(FIELDS)})
    data = _get(f"{root}/v1/structures?{query}", timeout)
    return [Entry(provider, str(item["id"]), item["attributes"], f"{root}/v1/structures/{item['id']}")
            for item in data.get("data", [])[:limit]]


def get_entry(provider: str, entry_id: str, timeout: float = 60.0) -> Entry:
    """One structure by its id."""
    root = base_url(provider)
    url = f"{root}/v1/structures/{urllib.parse.quote(entry_id)}"
    item = _get(f"{url}?response_fields={','.join(FIELDS)}", timeout)["data"]
    return Entry(provider, str(item["id"]), item["attributes"], url)


def entry_to_atoms(attributes: dict[str, Any]):
    """ASE ``Atoms`` of an OPTIMADE structure (one element per species; no partial occupancy)."""
    from ase import Atoms

    symbol = {}
    for species in attributes.get("species") or []:
        symbols = species.get("chemical_symbols") or []
        if len(symbols) != 1 or symbols[0] in ("X", "vacancy"):
            raise ValueError(f"species {species.get('name')!r} is not a single element (disorder or vacancy)")
        symbol[species["name"]] = symbols[0]
    sites = attributes["species_at_sites"]
    return Atoms(symbols=[symbol.get(name, name) for name in sites],
                 positions=np.asarray(attributes["cartesian_site_positions"], dtype=float),
                 cell=np.asarray(attributes["lattice_vectors"], dtype=float), pbc=True)


def layer_atoms(attributes: dict[str, Any], vacuum: Optional[float] = None):
    """The structure as an MLM layer: the non-periodic direction becomes c, along z; a along
    x, b in the xy plane; the layer centred in c (``vacuum``: total vacuum in Å, default: as in
    the database). Raises ``ValueError`` unless exactly one direction is non-periodic."""
    from ase import Atoms

    dimension_types = list(attributes.get("dimension_types") or [])
    if dimension_types.count(0) != 1:
        raise ValueError(f"not a layer: dimension_types = {dimension_types} (MLM needs exactly one "
                         "non-periodic direction, as in the 2D databases mc2d and 2dmatpedia)")
    atoms = entry_to_atoms(attributes)
    axis = dimension_types.index(0)
    order = [(axis + 1) % 3, (axis + 2) % 3, axis]  # cyclic: keeps the cell right-handed
    cell = np.asarray(atoms.cell)[order]
    a, b, c = cell
    normal = np.cross(a, b)
    normal /= np.linalg.norm(normal)
    if c @ normal < 0:  # c must point to the side of a x b; flip the plane to keep right-handedness
        a, b = b, a
        normal = -normal
    x = a / np.linalg.norm(a)
    y = np.cross(normal, x)
    rotation = np.array([x, y, normal])  # rows: new axes in old coordinates
    positions = atoms.positions @ rotation.T
    in_plane = np.array([a @ rotation.T, b @ rotation.T])
    in_plane[:, 2] = 0.0
    stored_height = float(c @ normal)
    # The layer may straddle the cell boundary along c: cut the periodic c direction at its
    # largest empty gap, so that the atoms form one contiguous slab.
    z = positions[:, 2] % stored_height
    heights = np.sort(z)
    gaps = np.diff(np.r_[heights, heights[0] + stored_height])
    cut = heights[(int(np.argmax(gaps)) + 1) % len(heights)]  # the lowest atom above the largest gap
    z = (z - cut) % stored_height
    positions[:, 2] = z
    thickness = float(z.max() - z.min())
    height = stored_height if vacuum is None else thickness + float(vacuum)
    if height <= thickness:
        raise ValueError(f"c ({height:.2f} Å) is not longer than the layer is thick ({thickness:.2f} Å)")
    positions[:, 2] = z - z.min() + (height - thickness) / 2  # centred in c
    layer = Atoms(symbols=atoms.get_chemical_symbols(), positions=positions,
                  cell=[in_plane[0], in_plane[1], [0.0, 0.0, height]], pbc=True)
    layer.wrap()
    return layer


#: A lattice this close (relative) to hexagonal or square is made exactly so by :func:`symmetrize`.
SYMMETRIZE_TOL = 1e-6


def symmetrize(layer) -> float:
    """Make a nearly hexagonal (|a1| = |a2|, 60°/120°) or square in-plane lattice exactly so,
    keeping the fractional coordinates; returns how far an atom moved (Å; 0 if unchanged).

    Databases store cells to ~8 digits, so a hexagonal layer is hexagonal only to ~1e-8; the
    exact searches of identical hexagonal/square layers (:mod:`MLM.exact_scan`) need it exact.
    """
    cell = np.asarray(layer.cell).copy()
    a1, a2 = cell[0, :2], cell[1, :2]
    length = (np.linalg.norm(a1) + np.linalg.norm(a2)) / 2
    if abs(np.linalg.norm(a1) - np.linalg.norm(a2)) > SYMMETRIZE_TOL * length:
        return 0.0
    angle = np.degrees(np.arccos(np.clip(a1 @ a2 / (np.linalg.norm(a1) * np.linalg.norm(a2)), -1, 1)))
    ideal = [target for target in (60.0, 90.0, 120.0) if abs(angle - target) < np.degrees(SYMMETRIZE_TOL)]
    if not ideal:
        return 0.0
    fractional = layer.get_scaled_positions(wrap=False)
    sign = np.sign(a1[0] * a2[1] - a1[1] * a2[0])  # keep the handedness of (a1, a2)
    theta = np.radians(ideal[0])
    cell[0, :2] = [length, 0.0]
    cell[1, :2] = [length * np.cos(theta), sign * length * np.sin(theta)]
    old_positions = layer.positions.copy()
    layer.set_cell(cell, scale_atoms=False)
    layer.set_scaled_positions(fractional)
    return float(np.abs(layer.positions - old_positions).max())


def write_layer(entry: Entry, path: PathLike, vacuum: Optional[float] = None, exact_lattice: bool = True) -> Path:
    """Write ``entry`` as an MLM-ready POSCAR (Direct coordinates); the first line says where
    it came from. ``exact_lattice``: make a nearly hexagonal/square lattice exact
    (:func:`symmetrize`; noted in the first line). Returns the path."""
    from ase.io import write

    layer = layer_atoms(entry.attributes, vacuum)
    moved = symmetrize(layer) if exact_lattice else 0.0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, layer, format="vasp", direct=True, sort=False)
    lines = path.read_text().splitlines(keepends=True)
    note = f"; lattice made exactly hexagonal/square, atoms moved <= {moved:.1e} A" if moved else ""
    lines[0] = f"{entry.formula} from OPTIMADE {entry.provider}:{entry.id} ({entry.url}){note}\n"  # a comment
    path.write_text("".join(lines))
    return path


def describe(entries: Sequence[Entry]) -> str:
    """A numbered list for the command line."""
    return "\n".join(f"[{number}] {entry}" for number, entry in enumerate(entries))
