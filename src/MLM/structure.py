"""The structure *recipe*: one record per (multi)layer moiré candidate.

A :class:`MoireStructure` holds **metadata only** — lattice vectors, twist angles,
residuals, the ids of its parents and the paths to the primitive POSCAR files.
It never holds atom coordinates. Atoms are rebuilt on demand (see ``MLM.build``)
by following the ``parents`` links back to the level-0 roots.

Every record, whatever its level, is written to YAML with the *same* keys
(``null`` where a field does not apply). See ``docs/DESIGN.md`` §5 for the schema.

Frame convention
----------------
Every record lives in its own 2-D Cartesian frame: the frame of its **bottom
layer**, in which that layer is unrotated. ``lattice_vectors`` and
``layer_rotations`` are expressed in that frame. When two blocks are combined
(``MLM.search``), the upper block is rotated rigidly by ``twist`` (anticlockwise,
degrees) relative to the lower block's frame, and the new record inherits the
lower block's frame.

Example
-------
>>> root = MoireStructure.from_poscar("moire_structures/bto/bto_1-layer.vasp", "bto")
>>> root.level, root.n_layers, root.twist
(0, 1, None)
>>> path = root.to_yaml("runs/demo/yamls")          # doctest: +SKIP
>>> MoireStructure.from_yaml(path) == root           # doctest: +SKIP
True
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import yaml

from MLM.angle_between import angle_between
from MLM.io import read_structure

#: libyaml's C dumper/loader when PyYAML was built with it (same files, ~4x faster to
#: write), else the pure-Python ones.
_YAML_DUMPER = getattr(yaml, "CSafeDumper", yaml.SafeDumper)
_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

PathLike = Union[str, Path]

#: Order of the keys in every YAML recipe. The first twelve are the agreed schema
#: (DESIGN.md §5); the last five were added because the rebuild / index need them
#: (DESIGN.md §5.1). Keep this tuple and ``to_dict`` in sync.
SCHEMA_KEYS: tuple[str, ...] = (
    "id",
    "level",
    "n_layers",
    "material",
    "parents",
    "twist",
    "lattice_vectors",
    "angle_between_vectors",
    "residual",
    "cumulative_residual",
    "source_poscar",
    "units",
    # --- added fields ---
    "twist_sequence",
    "layer_rotations",
    "layer_residuals",
    "coefficients",
    "layer_strains",
    "strain_energy",
    "search_box",
    "schema_version",
)

#: Version of the YAML recipe format. Increase it when the schema changes and add a
#: step to :func:`migrate_record` so that older files keep loading.
#:
#: - 1: the original schema (no ``layer_strains``, no ``schema_version`` key)
#: - 2: ``layer_strains`` (heterostrain) and ``schema_version`` added
#: - 3: ``strain_energy`` (meV/Å², from per-layer elastic constants) added
#: - 4: ``search_box`` (n range an adaptive search reached, and why it stopped) added
SCHEMA_VERSION = 4

#: Number of hex characters of the sha1 hash used in the id.
HASH_LENGTH = 6

#: Floats are rounded to this many decimals (1e-8 Å / 1e-8 degree) before hashing,
#: so that floating-point noise from the angle grid does not change the id.
HASH_DECIMALS = 8


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _to_builtin(value: Any) -> Any:
    """Recursively convert NumPy scalars/arrays into plain Python types.

    ``yaml.safe_dump`` only understands ``dict``/``list``/``str``/``int``/
    ``float``/``bool``/``None``; it refuses ``np.float64`` and ``np.ndarray``.

    >>> _to_builtin({"a": np.float64(1.5), "b": np.array([1, 2])})
    {'a': 1.5, 'b': [1, 2]}
    """
    if isinstance(value, dict):
        return {key: _to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return _to_builtin(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _rounded_for_hash(value: Any) -> Any:
    """Round every float in a nested dict/list to :data:`HASH_DECIMALS` decimals.

    ``+ 0.0`` turns ``-0.0`` into ``0.0`` so that a tiny negative noise value and a tiny
    positive one hash the same.

    >>> _rounded_for_hash({"twist": 22.620000000000097, "r": [-1e-15, 3.39128345e-05]})
    {'twist': 22.62, 'r': [0.0, 3.391e-05]}
    """
    if isinstance(value, dict):
        return {key: _rounded_for_hash(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rounded_for_hash(item) for item in value]
    if isinstance(value, float):
        return round(value, HASH_DECIMALS) + 0.0
    return value


def migrate_record(data: dict[str, Any]) -> dict[str, Any]:
    """Bring a recipe dict written by any older MLM up to :data:`SCHEMA_VERSION`.

    Files without a ``schema_version`` key are version 1. Each step below upgrades by
    one version; the input dict is not modified.

    >>> migrate_record({"n_layers": 1})["layer_strains"], migrate_record({"n_layers": 1})["schema_version"]
    ([[[0.0, 0.0], [0.0, 0.0]]], 4)
    """
    data = dict(data)
    version = int(data.get("schema_version", 1))
    if version > SCHEMA_VERSION:
        raise ValueError(f"recipe has schema_version {version}, but this MLM reads up to "
                         f"{SCHEMA_VERSION}: please update MLM")
    if version < 2:  # 1 -> 2: layer_strains added (unstrained = zeros)
        data.setdefault("layer_strains", [[[0.0, 0.0], [0.0, 0.0]] for _ in range(int(data["n_layers"]))])
        version = 2
    if version < 3:  # 2 -> 3: strain_energy added (unknown = null)
        data.setdefault("strain_energy", None)
        version = 3
    if version < 4:  # 3 -> 4: search_box added (fixed-box search = null)
        data.setdefault("search_box", None)
        version = 4
    data["schema_version"] = version
    return data


def material_label(materials: Sequence[str]) -> str:
    """Material part of an id: a homostructure collapses to one label.

    >>> material_label(["bto", "bto", "bto"])
    'bto'
    >>> material_label(["pto", "sto"])
    'pto_sto'
    """
    if len(set(materials)) == 1:
        return materials[0]
    return "_".join(materials)


def resolve_path(path: PathLike, search_dirs: Sequence[PathLike] = ()) -> Path:
    """Find a (possibly relative) file path.

    ``source_poscar`` entries are stored exactly as the user wrote them, usually
    relative to the repository root. This function tries, in order: the path
    itself (absolute, or relative to the current working directory), then the
    path relative to each directory in ``search_dirs``.

    >>> resolve_path("moire_structures/bto/bto_1-layer.vasp", [".."])  # doctest: +SKIP
    PosixPath('../moire_structures/bto/bto_1-layer.vasp')
    """
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    for directory in search_dirs:
        joined = Path(directory) / candidate
        if joined.exists():
            return joined
    tried = [str(candidate)] + [str(Path(d) / candidate) for d in search_dirs]
    raise FileNotFoundError(f"Could not find {path!s}; tried: {tried}")


@lru_cache(maxsize=None)
def _read_primitive_cached(resolved_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read a layer file once and cache it (search and build read the same files often).

    Any format ASE reads works: POSCAR/CONTCAR in every variant (scale factor, Direct
    coordinates, Selective Dynamics) and CIF.
    """
    atoms = read_structure(resolved_path)
    cell = np.array(atoms.cell, dtype=float)
    _check_in_plane(cell, resolved_path)
    coords = np.atleast_2d(np.array(atoms.positions, dtype=float))
    in_plane = cell[:2, :2].copy()
    return in_plane, cell, np.array(atoms.get_chemical_symbols()), coords


def _check_in_plane(cell: np.ndarray, path: str) -> None:
    """MLM assumes a, b lie in the xy plane and c points along z."""
    if not np.allclose(cell[:2, 2], 0.0) or not np.allclose(cell[2, :2], 0.0):
        raise ValueError(
            f"{path}: lattice vectors a, b must lie in the xy plane and c along z "
            f"(got\n{cell})."
        )


#: (path as given, search dirs, working directory) -> resolved absolute path. The index
#: asks for every candidate's layer files, and resolving them (several ``stat`` calls and
#: ``realpath``) cost more than everything else it does.
_RESOLVED_PATHS: dict[tuple[str, tuple[str, ...], str], str] = {}


def _resolved_layer_file(poscar: PathLike, search_dirs: Sequence[PathLike]) -> str:
    key = (str(poscar), tuple(str(directory) for directory in search_dirs), os.getcwd())
    resolved = _RESOLVED_PATHS.get(key)
    if resolved is None or not os.path.exists(resolved):
        resolved = str(resolve_path(poscar, search_dirs).resolve())
        _RESOLVED_PATHS[key] = resolved
    return resolved


def read_primitive(poscar: PathLike, search_dirs: Sequence[PathLike] = ()) -> dict[str, np.ndarray]:
    """Read a primitive-layer POSCAR (cached).

    Returns a dict with ``in_plane`` (2x2, rows a1, a2), ``cell`` (3x3),
    ``atom_types`` (one symbol per atom) and ``coords`` (N x 3, Cartesian).

    >>> prim = read_primitive("moire_structures/bto/bto_1-layer.vasp")  # doctest: +SKIP
    >>> prim["in_plane"]                                                 # doctest: +SKIP
    array([[3.9903790951, 0.], [0., 3.9903790951]])
    """
    in_plane, cell, atom_types, coords = _read_primitive_cached(_resolved_layer_file(poscar, search_dirs))
    # Return copies so that callers cannot corrupt the cache by editing arrays.
    return {
        "in_plane": in_plane.copy(),
        "cell": cell.copy(),
        "atom_types": atom_types.copy(),
        "coords": coords.copy(),
    }


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------
@dataclass(eq=False)
class MoireStructure:
    """Metadata recipe for one commensurate (multi)layer cell.

    Construct roots with :meth:`from_poscar` and read saved records with
    :meth:`from_yaml`. Records of level >= 1 are produced by
    ``MLM.search.search_pair``. If ``id`` is left empty it is generated from the
    content (see :meth:`make_id`).

    Attributes mirror the YAML keys; see ``docs/DESIGN.md`` §5 for their meaning.
    """

    level: int
    n_layers: int
    material: list[str]
    parents: list[str]
    twist: Optional[float]
    lattice_vectors: np.ndarray
    residual: Optional[float]
    cumulative_residual: Optional[float]
    source_poscar: list[str]
    units: str = "angstrom"
    twist_sequence: list[float] = field(default_factory=list)
    layer_rotations: list[float] = field(default_factory=lambda: [0.0])
    layer_residuals: Optional[list[float]] = None
    coefficients: Optional[dict[str, list[list[int]]]] = None
    layer_strains: list[list[list[float]]] = field(default_factory=list)
    strain_energy: Optional[float] = None
    search_box: Optional[dict[str, Any]] = None
    id: str = ""

    def __post_init__(self) -> None:
        # Normalise types once, so that the rest of the code can rely on them.
        self.lattice_vectors = np.asarray(self.lattice_vectors, dtype=float).reshape(2, 2)
        self.material = [str(label) for label in self.material]
        self.parents = [str(parent) for parent in self.parents]
        self.source_poscar = [str(path) for path in self.source_poscar]
        self.layer_rotations = [float(angle) for angle in self.layer_rotations]
        self.twist_sequence = [float(angle) for angle in self.twist_sequence]
        if self.layer_residuals is not None:
            self.layer_residuals = [float(value) for value in self.layer_residuals]
        if not self.layer_strains:
            # Unstrained layers (also: recipes written before the strain feature).
            self.layer_strains = [[[0.0, 0.0], [0.0, 0.0]] for _ in range(self.n_layers)]
        self.layer_strains = [np.asarray(tensor, dtype=float).reshape(2, 2).tolist() for tensor in self.layer_strains]
        self._validate()
        if not self.id:
            self.id = self.make_id()

    def _validate(self) -> None:
        """Catch inconsistent records early (cheap checks only)."""
        if self.level != self.n_layers - 1:
            raise ValueError(f"level must be n_layers - 1, got level={self.level}, n_layers={self.n_layers}")
        for name in ("material", "source_poscar", "layer_rotations", "layer_strains"):
            if len(getattr(self, name)) != self.n_layers:
                raise ValueError(f"{name} must have one entry per layer ({self.n_layers}), got {getattr(self, name)}")
        if self.level == 0:
            not_null = [name for name in ("twist", "residual", "cumulative_residual")
                        if getattr(self, name) is not None]
            if self.parents or not_null:
                raise ValueError(f"a level-0 record must have parents=[] and null {not_null}")

    # --- alternative constructors -------------------------------------------
    @classmethod
    def from_poscar(
        cls,
        file_path: PathLike,
        material: str,
        units: str = "angstrom",
        search_dirs: Sequence[PathLike] = (),
    ) -> "MoireStructure":
        """Build a level-0 (root) record from a primitive-layer POSCAR.

        ``file_path`` is stored exactly as given (it is the pointer used later to
        rebuild atoms), so prefer paths relative to the repository root.

        >>> root = MoireStructure.from_poscar("moire_structures/bto/bto_1-layer.vasp", "bto")
        >>> root.lattice_vectors.tolist()
        [[3.9903790951, 0.0], [0.0, 3.9903790951]]
        """
        primitive = read_primitive(file_path, search_dirs)
        return cls(
            level=0,
            n_layers=1,
            material=[material],
            parents=[],
            twist=None,
            lattice_vectors=primitive["in_plane"],
            residual=None,
            cumulative_residual=None,
            source_poscar=[str(file_path)],
            units=units,
            twist_sequence=[],
            layer_rotations=[0.0],
            layer_residuals=None,
            coefficients=None,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MoireStructure":
        """Rebuild a record from the plain dict produced by :meth:`to_dict`.

        ``angle_between_vectors`` is derived from ``lattice_vectors``, so the stored
        value is ignored. Unknown keys raise an error rather than being silently lost.

        >>> root = MoireStructure.from_poscar("moire_structures/bto/bto_1-layer.vasp", "bto")
        >>> MoireStructure.from_dict(root.to_dict()) == root
        True
        """
        data = migrate_record(data)
        unknown = set(data) - set(SCHEMA_KEYS)
        if unknown:
            raise ValueError(f"unknown keys in structure record: {sorted(unknown)}")
        derived = {"angle_between_vectors", "schema_version"}  # recomputed / format metadata
        kwargs = {key: value for key, value in data.items() if key not in derived}
        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, path: PathLike) -> "MoireStructure":
        """Read a record from a YAML recipe (``yaml.safe_load`` only).

        >>> record = MoireStructure.from_yaml("runs/demo/yamls/bto_1_406932.yaml")  # doctest: +SKIP
        """
        with open(path, "r", encoding="utf-8") as handle:
            data = yaml.load(handle, Loader=_YAML_LOADER)  # safe loader (C or Python)
        return cls.from_dict(data)

    @classmethod
    def from_yaml_text(cls, text: str) -> "MoireStructure":
        """Read a record from YAML text (:meth:`to_yaml_text`; safe loader only)."""
        return cls.from_dict(yaml.load(text, Loader=_YAML_LOADER))

    @classmethod
    def from_json_text(cls, text: str) -> "MoireStructure":
        """Read a record from :meth:`to_json_text` (how ``index.sqlite`` stores recipes)."""
        return cls.from_dict(json.loads(text))

    # --- serialisation --------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Plain-Python dict in schema order, ready for ``yaml.safe_dump``.

        >>> MoireStructure.from_poscar("moire_structures/bto/bto_1-layer.vasp", "bto").to_dict()["twist"] is None
        True
        """
        data = {
            "id": self.id,
            "level": self.level,
            "n_layers": self.n_layers,
            "material": list(self.material),
            "parents": list(self.parents),
            "twist": self.twist,
            "lattice_vectors": self.lattice_vectors,
            "angle_between_vectors": self.angle_between_vectors,
            "residual": self.residual,
            "cumulative_residual": self.cumulative_residual,
            "source_poscar": list(self.source_poscar),
            "units": self.units,
            "twist_sequence": list(self.twist_sequence),
            "layer_rotations": list(self.layer_rotations),
            "layer_residuals": self.layer_residuals,
            "coefficients": self.coefficients,
            "layer_strains": [[list(row) for row in tensor] for tensor in self.layer_strains],
            "strain_energy": None if self.strain_energy is None else float(self.strain_energy),
            "search_box": None if self.search_box is None else dict(self.search_box),
            "schema_version": SCHEMA_VERSION,
        }
        return _to_builtin(data)

    def to_json_text(self) -> str:
        """The recipe as compact JSON: the same content as the YAML recipe (``to_dict``), ~10x
        faster to read back; ``to_yaml_text`` of the record read back gives the same file."""
        return json.dumps(self.to_dict(), separators=(",", ":"))

    def to_yaml_text(self) -> str:
        """The YAML recipe as text (what :meth:`to_yaml` writes)."""
        return yaml.dump(self.to_dict(), Dumper=_YAML_DUMPER, sort_keys=False, default_flow_style=None)

    def to_yaml(self, directory: PathLike, text: Optional[str] = None) -> Path:
        """Write ``<directory>/<id>.yaml`` and return its path.

        ``text``: the recipe from :meth:`to_yaml_text`, if already made (search workers
        make it, so that the main process only writes files).

        >>> path = root.to_yaml("runs/demo/yamls")   # doctest: +SKIP
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.id}.yaml"
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(self.to_yaml_text() if text is None else text)
        return path

    # --- identity -------------------------------------------------------------
    def content_hash(self) -> str:
        """sha1 (first :data:`HASH_LENGTH` hex chars) over the canonical record.

        "Canonical" = every field except ``id``, with every float rounded to
        :data:`HASH_DECIMALS` decimals, serialised as JSON with sorted keys.

        - Two records with identical content get the same id, and two matches that
          only differ beyond the 2nd decimal of the twist (the filename) do not.
        - Rounding makes the id independent of floating-point noise: the same cell
          found with ``np.arange(1, 45, 0.01)`` (twist 22.620000000000097) and with
          ``np.arange(22, 23, 0.01)`` (22.62000000000041) gets the same id.
          The YAML file itself keeps full precision.
        - ``layer_strains`` is left out when every layer is unstrained, so recipes
          without strain keep the ids they had before strain support was added.
        - ``search_box`` is left out: the same cell found with a larger n range keeps its id.
        """
        content = _rounded_for_hash(self.to_dict())
        content.pop("id")
        content.pop("schema_version")  # file-format metadata, not content: ids survive upgrades
        content.pop("search_box")  # how the search ran, not what it found: same cell, same id
        if not self.is_strained:
            content.pop("layer_strains")
        if content.get("strain_energy") is None:  # only hashed when known: older ids unchanged
            content.pop("strain_energy")
        canonical = json.dumps(content, sort_keys=True, separators=(",", ":"))
        return hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:HASH_LENGTH]

    def make_id(self) -> str:
        """``<material>_<n_layers>[_<angles>]_<hash>``; see DESIGN.md §6.

        The naming is provisional — code must read the ``id`` stored in the file
        and never parse it.

        >>> MoireStructure.from_poscar("moire_structures/bto/bto_1-layer.vasp", "bto").make_id()  # doctest: +SKIP
        'bto_1_406932'
        """
        parts = [material_label(self.material), str(self.n_layers)]
        parts += [f"{angle:.2f}" for angle in self.twist_sequence]
        parts.append(self.content_hash())
        return "_".join(parts)

    # --- derived properties -----------------------------------------------------
    @property
    def angle_between_vectors(self) -> float:
        """Angle between ``a1`` and ``a2`` in degrees (reuses ``MLM.angle_between``)."""
        a1, a2 = self.lattice_vectors
        return angle_between(a1, a2)

    @property
    def cell_area(self) -> float:
        """Area of the in-plane cell, |a1 x a2|, in ``units``²."""
        return float(abs(np.linalg.det(self.lattice_vectors)))

    @property
    def is_root(self) -> bool:
        """True for level-0 (monolayer) records."""
        return self.level == 0

    @property
    def is_strained(self) -> bool:
        """True if any layer carries a non-zero strain."""
        return any(value != 0.0 for tensor in self.layer_strains for row in tensor for value in row)

    def strain_tensors(self) -> list[np.ndarray]:
        """Per-layer strain tensors as fractions (``layer_strains`` is stored in percent)."""
        return [np.asarray(tensor) / 100.0 for tensor in self.layer_strains]

    @property
    def max_strain(self) -> float:
        """Largest absolute principal strain over all layers, in percent (0 if unstrained)."""
        return max(float(np.max(np.abs(np.linalg.eigvalsh(np.asarray(t))))) for t in self.layer_strains)

    @property
    def interface_twists(self) -> list[float]:
        """Twist of every interface in stacking order (deg): layer 1→2, 2→3, ...

        ``twist_sequence`` (and the id) list the same twists in the order the tournament
        joined the blocks, e.g. interfaces 1, 3, 2, 4 for five layers.
        """
        return [float(upper - lower) for lower, upper in zip(self.layer_rotations, self.layer_rotations[1:])]

    def atom_counts(self, search_dirs: Sequence[PathLike] = ()) -> list[int]:
        """Atoms each layer contributes to the cell (primitive cells in the cell x atoms per cell).

        Strained layers are counted with their strained primitive area. Raises
        ``FileNotFoundError`` if a layer's POSCAR cannot be found.
        """
        counts = []
        for poscar, strain in zip(self.source_poscar, self.strain_tensors()):
            primitive = read_primitive(poscar, search_dirs)
            area = abs(np.linalg.det(primitive["in_plane"])) * abs(np.linalg.det(np.eye(2) + strain))
            counts.append(int(round(self.cell_area / area)) * len(primitive["coords"]))
        return counts

    @property
    def worst_layer_residual(self) -> Optional[float]:
        """max(layer_residuals): the real commensurability error of this cell, in Å."""
        if self.layer_residuals is None:
            return None
        return max(self.layer_residuals)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MoireStructure):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __repr__(self) -> str:
        twist = "None" if self.twist is None else f"{self.twist:.4f}"
        return f"MoireStructure(id={self.id!r}, n_layers={self.n_layers}, twist={twist})"
