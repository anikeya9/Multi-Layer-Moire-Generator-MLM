"""Run directory storage, the index table, and the "jump to a structure" helpers.

A run directory looks like::

    runs/<run_name>/
      stack_spec.yaml     # the job that produced this run
      yamls/*.yaml        # one recipe per structure, all levels, roots included
      index.csv           # one row per recipe: scalar fields + round/passed_filter/path

``index.csv`` exists so that filtering thousands of candidates never requires
parsing thousands of YAML files. The YAML files remain the source of truth; the
index can always be regenerated from them with :func:`rebuild_index`.

Very large runs use ``index_format="sqlite"`` instead: ``index.sqlite`` holds the index
(table ``structures``) *and* every recipe (table ``recipes``: the recipe's content as
zlib-compressed JSON, ~10x faster to read than YAML),
written in batches while the run goes on, so the run never holds all rows in memory and
writes no YAML files (one per candidate: 171 223 files and 0.7 GB for a 40 000-atom
five-layer graphene run, 0.1 GB in the table). :func:`get` reads recipes from either
place; :func:`export_recipes` writes YAML files of chosen structures on demand.

Query helpers (all take the run directory):

- :func:`load_index` → ``pandas.DataFrame``
- :func:`find`       → filtered ``DataFrame``
- :func:`get`        → one :class:`~MLM.structure.MoireStructure`
- :func:`get_many`   → several, in one query (SQLite runs)
- :func:`lineage`    → the tree of ancestors back to the roots
"""

from __future__ import annotations

import sqlite3
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Optional, Sequence, Union, overload

import pandas as pd

from MLM.structure import MoireStructure, PathLike

INDEX_FILENAME = "index.csv"
#: Alternative index for very large runs (``index_format="sqlite"``): one table, "structures".
SQLITE_FILENAME = "index.sqlite"
SQLITE_TABLE = "structures"
#: Table of the recipes in ``index.sqlite``: (id, zlib-compressed JSON of the recipe).
RECIPES_TABLE = "recipes"
INDEX_FORMATS = ("csv", "sqlite")
YAML_DIRNAME = "yamls"
SPEC_FILENAME = "stack_spec.yaml"

#: Columns of ``index.csv``, in order. Lists are stored as joined strings
#: (``material`` with ",", ``parents`` and ``twists`` with ";") so that every cell is a scalar.
#: ``twists`` are the interface twists in stacking order (layer 1→2, 2→3, ...); ``twist`` is
#: the twist of the last search only. ``n_atoms`` is empty if a layer's POSCAR was not found.
INDEX_COLUMNS: tuple[str, ...] = (
    "id",
    "level",
    "n_layers",
    "material",
    "parents",
    "twist",
    "twists",
    "angle_between_vectors",
    "residual",
    "cumulative_residual",
    "max_layer_residual",
    "max_strain",
    "strain_energy",
    "cell_area",
    "n_atoms",
    "a1_length",
    "a2_length",
    "units",
    "round",
    "passed_filter",
    "path",
)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def _n_atoms(record: MoireStructure, search_dirs: Sequence[PathLike]) -> Optional[int]:
    try:
        return sum(record.atom_counts(search_dirs))
    except (FileNotFoundError, ValueError):
        return None


def index_row(record: MoireStructure, round_number: int, passed_filter: bool, path: str,
              search_dirs: Sequence[PathLike] = ()) -> dict:
    """One ``index.csv`` row for ``record`` (``path`` relative to the run directory).

    ``search_dirs``: where relative POSCAR paths are looked for (for ``n_atoms``).
    """
    a1, a2 = record.lattice_vectors
    return {
        "id": record.id,
        "level": record.level,
        "n_layers": record.n_layers,
        "material": ",".join(record.material),
        "parents": ";".join(record.parents),
        "twist": record.twist,
        "twists": ";".join(f"{twist:.6f}" for twist in record.interface_twists),
        "angle_between_vectors": record.angle_between_vectors,
        "residual": record.residual,
        "cumulative_residual": record.cumulative_residual,
        "max_layer_residual": record.worst_layer_residual,
        "max_strain": record.max_strain,
        "strain_energy": record.strain_energy,
        "cell_area": record.cell_area,
        "n_atoms": _n_atoms(record, search_dirs),
        "a1_length": float((a1 @ a1) ** 0.5),
        "a2_length": float((a2 @ a2) ** 0.5),
        "units": record.units,
        "round": round_number,
        "passed_filter": bool(passed_filter),
        "path": path,
    }


def prepare_row(record: MoireStructure, search_dirs: Sequence[PathLike]) -> dict:
    """:func:`index_row` of a record stored in a run directory whose ``search_dirs`` are given
    (:meth:`RunStore.prepare_row`), without ``round`` and ``passed_filter``."""
    row = index_row(record, 0, False, f"{YAML_DIRNAME}/{record.id}.yaml", search_dirs)
    del row["round"], row["passed_filter"]
    return row


#: SQLite column types of the index table (as pandas' ``to_sql`` chose them, except
#: ``strain_energy``, which it made TEXT when every value was missing).
_SQL_TYPES = {"id": "TEXT", "level": "INTEGER", "n_layers": "INTEGER", "material": "TEXT", "parents": "TEXT",
              "twists": "TEXT", "n_atoms": "INTEGER", "units": "TEXT", "round": "INTEGER",
              "passed_filter": "INTEGER", "path": "TEXT"}
_INDEXED_COLUMNS = ("id", "n_layers", "cumulative_residual", "max_layer_residual", "cell_area")
#: Rows (and recipes) buffered before they are written to ``index.sqlite`` in one transaction.
SQLITE_BATCH = 5000


def _create_sqlite_tables(connection: sqlite3.Connection) -> None:
    columns = ", ".join(f'"{name}" {_SQL_TYPES.get(name, "REAL")}' for name in INDEX_COLUMNS)
    connection.execute(f"CREATE TABLE IF NOT EXISTS {SQLITE_TABLE} ({columns})")
    connection.execute(f"CREATE TABLE IF NOT EXISTS {RECIPES_TABLE} (id TEXT PRIMARY KEY, recipe BLOB)")
    for column in _INDEXED_COLUMNS:
        connection.execute(f"CREATE INDEX IF NOT EXISTS idx_{column} ON {SQLITE_TABLE} ({column})")


def compress_recipe(json_text: str) -> bytes:
    """A recipe (:meth:`MoireStructure.to_json_text`) as stored in the ``recipes`` table."""
    return zlib.compress(json_text.encode("utf-8"), 1)


def recipe_from_blob(blob: bytes) -> MoireStructure:
    """The record stored in the ``recipes`` table."""
    return MoireStructure.from_json_text(zlib.decompress(blob).decode("utf-8"))


@dataclass
class RunStore:
    """Writes the recipes and the index of a run directory.

    The tree driver uses one ``RunStore`` per run::

        store = RunStore("runs/demo")
        store.add(record, round_number=1, passed_filter=True)
        store.write_index()

    - ``index_format="csv"``: one YAML file per recipe; the rows are kept in memory and
      ``index.csv`` is rewritten by :meth:`write_index`.
    - ``index_format="sqlite"``: rows and recipes go to ``index.sqlite`` in batches of
      :data:`SQLITE_BATCH` (only the ids are kept in memory), and YAML files are written
      only if ``yaml_files=True``. A new store starts the tables afresh, unless
      :meth:`load_existing` (resume) was called first.
    """

    run_dir: Path
    rows: dict[str, dict] = field(default_factory=dict)
    index_format: str = "csv"
    yaml_files: Optional[bool] = None  # None: True for csv, False for sqlite
    _dirs: Optional[list[Path]] = field(default=None, init=False, repr=False, compare=False)
    _ids: set[str] = field(default_factory=set, init=False, repr=False, compare=False)
    _pending: list[tuple[dict, bytes]] = field(default_factory=list, init=False, repr=False, compare=False)
    _connection: Optional[sqlite3.Connection] = field(default=None, init=False, repr=False, compare=False)
    _resumed: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.run_dir = Path(self.run_dir)
        if self.index_format not in INDEX_FORMATS:
            raise ValueError(f"index_format must be one of {INDEX_FORMATS}, got {self.index_format!r}")
        if self.yaml_files is None:
            self.yaml_files = self.index_format == "csv"
        if not self.yaml_files and self.index_format == "csv":
            raise ValueError("yaml_files=False needs index_format='sqlite' (the recipes are then kept there)")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.yaml_files:
            (self.run_dir / YAML_DIRNAME).mkdir(parents=True, exist_ok=True)

    @property
    def streaming(self) -> bool:
        """True if rows and recipes go to ``index.sqlite`` as they come (``index_format="sqlite"``)."""
        return self.index_format == "sqlite"

    def __contains__(self, structure_id: str) -> bool:
        return structure_id in (self._ids if self.streaming else self.rows)

    def __len__(self) -> int:
        return len(self._ids) if self.streaming else len(self.rows)

    def add(self, record: MoireStructure, round_number: int, passed_filter: bool,
            yaml_text: Optional[str] = None, row: Optional[dict] = None,
            json_text: Optional[str] = None) -> Path:
        """Store ``record`` (if new) and its index row; returns the path of its YAML file
        (written only if ``yaml_files``).

        The same recipe can be produced more than once (e.g. the bilayers (1,2)
        and (3,4) of a homo-4-layer are identical): it is stored once, keeping
        the first round it appeared in.

        ``yaml_text``, ``json_text`` and ``row``: the recipe as YAML / JSON and the index row,
        if already made (:meth:`MoireStructure.to_yaml_text`, :meth:`~MoireStructure.to_json_text`,
        :meth:`prepare_row`; search workers make them, so that the main process only writes).
        """
        directory = self.run_dir / YAML_DIRNAME
        path = directory / f"{record.id}.yaml"
        new = record.id not in self
        if self.yaml_files and (new or not path.exists()):
            record.to_yaml(directory, yaml_text)
        if not new:
            return path
        row = dict(row) if row is not None else self.prepare_row(record)
        row.update({"round": round_number, "passed_filter": bool(passed_filter)})
        if not self.yaml_files:
            row["path"] = ""  # the recipe is only in index.sqlite (export_recipes writes files)
        if self.streaming:
            self._ids.add(record.id)
            text = record.to_json_text() if json_text is None else json_text
            self._pending.append((row, compress_recipe(text)))
            if len(self._pending) >= SQLITE_BATCH:
                self._flush()
        else:
            self.rows[record.id] = row
        return path

    def prepare_row(self, record: MoireStructure) -> dict:
        """``record``'s index row without ``round`` and ``passed_filter`` (set by :meth:`add`)."""
        return prepare_row(record, self._search_dirs())

    def _search_dirs(self) -> list[Path]:
        """The run directory and its ancestors (recipes store paths relative to the repository)."""
        if self._dirs is None:  # once per store: resolving the path for every record was slow
            run_dir = self.run_dir.resolve()
            self._dirs = [run_dir, *run_dir.parents]
        return self._dirs

    def load_existing(self) -> None:
        """Start from the rows of an existing index (used when resuming a run)."""
        if self.streaming:
            self._resumed = True
            path = self.run_dir / SQLITE_FILENAME
            if path.exists():
                with sqlite3.connect(path) as connection:
                    self._ids.update(row[0] for row in connection.execute(f"SELECT id FROM {SQLITE_TABLE}"))
                connection.close()
            return
        if index_path(self.run_dir) is None:
            return
        table = load_index(self.run_dir)
        for row in table.to_dict(orient="records"):
            # NaN (pandas' "missing") back to None, as written by index_row
            clean = {key: (None if isinstance(value, float) and value != value else value)
                     for key, value in row.items()}
            clean["parents"] = clean["parents"] or ""
            self.rows.setdefault(str(clean["id"]), clean)

    def write_index(self) -> Path:
        """Make the index current: rewrite ``index.csv`` from the rows collected so far, or
        write the buffered rows and recipes to ``index.sqlite``."""
        if self.streaming:
            self._flush()
            return self.run_dir / SQLITE_FILENAME
        return write_index(self.run_dir, list(self.rows.values()), self.index_format)

    def close(self) -> None:
        """Write what is buffered and close the database (streaming stores)."""
        if self.streaming:
            self._flush()
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def _open(self) -> sqlite3.Connection:
        if self._connection is None:
            connection = sqlite3.connect(self.run_dir / SQLITE_FILENAME)
            if not self._resumed:  # a new run in this directory: start the tables afresh
                connection.execute(f"DROP TABLE IF EXISTS {SQLITE_TABLE}")
                connection.execute(f"DROP TABLE IF EXISTS {RECIPES_TABLE}")
            _create_sqlite_tables(connection)
            connection.commit()
            self._connection = connection
        return self._connection

    def _flush(self) -> None:
        connection = self._open()
        if self._pending:
            names = ", ".join(f'"{name}"' for name in INDEX_COLUMNS)
            marks = ", ".join("?" for _ in INDEX_COLUMNS)
            with connection:  # one transaction
                connection.executemany(f"INSERT INTO {SQLITE_TABLE} ({names}) VALUES ({marks})",
                                       [tuple(_sql_value(row[name]) for name in INDEX_COLUMNS)
                                        for row, _ in self._pending])
                connection.executemany(f"INSERT OR REPLACE INTO {RECIPES_TABLE} (id, recipe) VALUES (?, ?)",
                                       [(row["id"], blob) for row, blob in self._pending])
            self._pending.clear()


def _sql_value(value):
    """Python value for an SQLite column (booleans as 0/1, NumPy scalars as Python ones)."""
    if isinstance(value, bool):
        return int(value)
    if hasattr(value, "item"):  # NumPy scalar
        return value.item()
    return value


def write_index(run_dir: PathLike, rows: Sequence[dict], index_format: str = "csv") -> Path:
    """Write ``rows`` to ``index.csv`` (default) or ``index.sqlite``, sorted by round, level, twist, id.

    SQLite is meant for very large runs: :func:`find` then filters with SQL instead of
    loading the whole table, and the most-used columns are indexed.
    """
    table = pd.DataFrame(list(rows), columns=list(INDEX_COLUMNS))
    table["n_atoms"] = pd.to_numeric(table["n_atoms"]).astype("Int64")  # whole numbers, empty if unknown
    table = table.sort_values(["round", "level", "twist", "id"], na_position="first", kind="stable")
    if index_format == "csv":
        path = Path(run_dir) / INDEX_FILENAME
        table.to_csv(path, index=False)
        return path
    if index_format != "sqlite":
        raise ValueError(f"index_format must be one of {INDEX_FORMATS}, got {index_format!r}")
    path = Path(run_dir) / SQLITE_FILENAME
    with sqlite3.connect(path) as connection:
        table.to_sql(SQLITE_TABLE, connection, if_exists="replace", index=False)
        for column in ("id", "n_layers", "cumulative_residual", "max_layer_residual", "cell_area"):
            connection.execute(f"CREATE INDEX IF NOT EXISTS idx_{column} ON {SQLITE_TABLE} ({column})")
    connection.close()
    return path


def index_path(run_dir: PathLike) -> Optional[Path]:
    """The run's index file: ``index.csv`` or ``index.sqlite`` (the newer one if both exist)."""
    candidates = [Path(run_dir) / name for name in (INDEX_FILENAME, SQLITE_FILENAME)]
    existing = [path for path in candidates if path.exists()]
    if not existing:
        return None
    return max(existing, key=lambda path: path.stat().st_mtime)


def _normalise(table: pd.DataFrame) -> pd.DataFrame:
    """Same column types for both formats (SQLite stores booleans as 0/1)."""
    table["passed_filter"] = table["passed_filter"].astype(bool)
    if "max_strain" not in table.columns:  # index written before strain support: all rigid
        table.insert(INDEX_COLUMNS.index("max_strain"), "max_strain", 0.0)
    if "strain_energy" not in table.columns:  # index written before elastic constants
        table.insert(INDEX_COLUMNS.index("strain_energy"), "strain_energy", float("nan"))
    if "twists" not in table.columns:  # index written before twists / n_atoms (rebuild_index adds them)
        table.insert(INDEX_COLUMNS.index("twists"), "twists", "")
    if "n_atoms" not in table.columns:
        table.insert(INDEX_COLUMNS.index("n_atoms"), "n_atoms", float("nan"))
    table["twists"] = table["twists"].fillna("").astype(str)
    table["parents"] = table["parents"].fillna("").astype(str)  # roots: "" (CSV read it back as NaN)
    for column in INDEX_COLUMNS:  # SQLite returns an all-NULL column as None objects
        if column in table.columns and _SQL_TYPES.get(column, "REAL") == "REAL":
            table[column] = pd.to_numeric(table[column]).astype(float)
    table["n_atoms"] = pd.to_numeric(table["n_atoms"]).astype("Int64")
    return table


def rebuild_index(run_dir: PathLike, passed_filter: bool = True) -> Path:
    """Regenerate ``index.csv`` from the YAML files alone.

    Useful if the index was deleted or YAMLs were copied in by hand. The YAML files
    do not know which round produced them or whether they passed the run's filters,
    so ``round`` is set to the record's tree depth and ``passed_filter`` to the given value.

    >>> rebuild_index("runs/bto_trilayer_demo")   # doctest: +SKIP
    """
    run_dir = Path(run_dir)
    records = {}
    for path in sorted((run_dir / YAML_DIRNAME).glob("*.yaml")):
        record = MoireStructure.from_yaml(path)
        records[record.id] = (record, path.relative_to(run_dir).as_posix())
    depth_cache: dict[str, int] = {}

    def depth(record_id: str) -> int:
        if record_id not in depth_cache:
            record = records[record_id][0]
            depth_cache[record_id] = 0 if record.is_root else 1 + max(depth(p) for p in record.parents)
        return depth_cache[record_id]

    search_dirs = [run_dir.resolve(), *run_dir.resolve().parents]
    rows = [index_row(record, depth(rid), passed_filter, rel, search_dirs) for rid, (record, rel) in records.items()]
    return write_index(run_dir, rows)


# ---------------------------------------------------------------------------
# Reading / querying
# ---------------------------------------------------------------------------
#: Row order of the index (``write_index`` sorts the same way; NULL twists, the roots, first).
_ROW_ORDER = '"round", level, twist, id'


def load_index(run_dir: PathLike) -> pd.DataFrame:
    """Read ``<run_dir>/index.csv`` as a pandas DataFrame.

    >>> table = load_index("runs/bto_trilayer_demo")      # doctest: +SKIP
    >>> table[["id", "n_layers", "twist", "cumulative_residual"]].head()   # doctest: +SKIP
    """
    path = index_path(run_dir)
    if path is None:
        raise FileNotFoundError(f"no {INDEX_FILENAME} or {SQLITE_FILENAME} in {run_dir}; did the run finish a round?")
    if path.name == SQLITE_FILENAME:
        with sqlite3.connect(path) as connection:
            table = pd.read_sql(f"SELECT * FROM {SQLITE_TABLE} ORDER BY {_ROW_ORDER}", connection)
        connection.close()
    else:
        table = pd.read_csv(path, keep_default_na=True, dtype={"twists": str})
    return _normalise(table)


def _material_matches(stored: str, wanted: Union[str, Sequence[str]]) -> bool:
    labels = stored.split(",")
    if isinstance(wanted, str):
        # A single label means "made only of this material" (any number of layers).
        return set(labels) == {wanted}
    return labels == list(wanted)


def find(
    run_dir: PathLike,
    n_layers: Optional[int] = None,
    max_cumulative_residual: Optional[float] = None,
    angle_between_vectors: Optional[float] = None,
    material: Union[str, Sequence[str], None] = None,
    passed_filter: Optional[bool] = None,
    max_residual: Optional[float] = None,
    max_layer_residual: Optional[float] = None,
    max_cell_area: Optional[float] = None,
    max_atoms: Optional[int] = None,
    twist_range: Optional[tuple[float, float]] = None,
    max_strain: Optional[float] = None,
    max_strain_energy: Optional[float] = None,
    angle_tol: float = 1e-3,
) -> pd.DataFrame:
    """Filter the index table; every argument left as ``None`` is ignored.

    - ``material="bto"`` keeps structures made only of bto; a list such as
      ``["pto", "sto"]`` must match the stacking order exactly.
    - ``angle_between_vectors`` matches within ``angle_tol`` degrees.
    - ``twist_range=(lo, hi)`` keeps rows with ``lo <= twist <= hi``.
    - ``max_atoms``: atoms in the cell (rows of old indexes without ``n_atoms`` are dropped).
    - ``max_strain`` (percent): largest absolute principal strain of any layer.
    - ``max_strain_energy`` (meV/Å²): rows without a known energy are dropped.

    Results are sorted by ``cumulative_residual`` (best first).

    >>> find("runs/bto_trilayer_demo", n_layers=3, max_cumulative_residual=1e-3)   # doctest: +SKIP
    """
    # Every numeric filter as (SQL condition, parameters, pandas mask function).
    conditions: list[tuple[str, tuple, Callable[[pd.DataFrame], pd.Series]]] = []

    def at_most(column: str, value: Optional[float]) -> None:
        if value is None:
            return

        def mask(table: pd.DataFrame) -> pd.Series:
            return table[column] <= value

        conditions.append((f"{column} <= ?", (value,), mask))

    if n_layers is not None:
        conditions.append(("n_layers = ?", (n_layers,), lambda t: t["n_layers"] == n_layers))
    at_most("cumulative_residual", max_cumulative_residual)
    at_most("residual", max_residual)
    at_most("max_layer_residual", max_layer_residual)
    at_most("cell_area", max_cell_area)
    at_most("n_atoms", max_atoms)
    at_most("max_strain", max_strain)
    at_most("strain_energy", max_strain_energy)
    if angle_between_vectors is not None:
        conditions.append(("ABS(angle_between_vectors - ?) <= ?", (angle_between_vectors, angle_tol),
                           lambda t: (t["angle_between_vectors"] - angle_between_vectors).abs() <= angle_tol))
    if twist_range is not None:
        low, high = twist_range
        conditions.append(("twist BETWEEN ? AND ?", (low, high), lambda t: t["twist"].between(low, high)))
    if passed_filter is not None:
        conditions.append(("passed_filter = ?", (int(passed_filter),),
                           lambda t: t["passed_filter"] == passed_filter))

    path = index_path(run_dir)
    if path is not None and path.name == SQLITE_FILENAME:
        # Large runs: let SQLite filter, so the whole table never has to be loaded.
        where = " AND ".join(sql for sql, _, _ in conditions) or "1"
        parameters = tuple(value for _, values, _ in conditions for value in values)
        try:
            with sqlite3.connect(path) as connection:
                result = pd.read_sql(f"SELECT * FROM {SQLITE_TABLE} WHERE {where} ORDER BY {_ROW_ORDER}",
                                     connection, params=parameters)
            connection.close()
            result = _normalise(result)
        except pd.errors.DatabaseError:  # an old index without a filtered column (n_atoms)
            path = None
    if path is None or path.name != SQLITE_FILENAME:
        table = load_index(run_dir)
        keep = pd.Series(True, index=table.index)
        for _, _, mask in conditions:
            keep &= mask(table)
        result = table[keep]
    if material is not None:
        result = result[result["material"].apply(lambda stored: _material_matches(stored, material))]
    return result.sort_values("cumulative_residual", na_position="first", kind="stable")


def _has_recipes(connection: sqlite3.Connection) -> bool:
    return connection.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                              (RECIPES_TABLE,)).fetchone() is not None


def _checked(record: MoireStructure, structure_id: str) -> MoireStructure:
    if record.id != structure_id:
        raise ValueError(f"the recipe stored for {structure_id!r} has the id {record.id!r}")
    return record


def get(run_dir: PathLike, structure_id: str) -> MoireStructure:
    """Load one structure by id (from ``index.sqlite``'s recipes, or the YAML file the index names).

    >>> trilayer = get("runs/bto_trilayer_demo", "bto_3_22.62_36.87_015688")   # doctest: +SKIP
    """
    path = index_path(run_dir)
    if path is not None and path.name == SQLITE_FILENAME:
        blob = None
        with sqlite3.connect(path) as connection:
            if _has_recipes(connection):
                blob = connection.execute(f"SELECT recipe FROM {RECIPES_TABLE} WHERE id = ?",
                                          (structure_id,)).fetchone()
            found = connection.execute(f"SELECT path FROM {SQLITE_TABLE} WHERE id = ?", (structure_id,)).fetchall()
        connection.close()
        if blob is not None:
            return _checked(recipe_from_blob(blob[0]), structure_id)
        paths = [row[0] for row in found if row[0]]
    else:
        table = load_index(run_dir)
        paths = list(table.loc[table["id"] == structure_id, "path"])
    if not paths:
        raise KeyError(f"{structure_id!r} is not in the index of {run_dir}")
    record = MoireStructure.from_yaml(Path(run_dir) / paths[0])
    if record.id != structure_id:
        raise ValueError(f"index row points to a file whose id is {record.id!r}, not {structure_id!r}")
    return record


#: Ids per query in :func:`get_many` (SQLite allows at most 32 766 parameters).
_IDS_PER_QUERY = 900


def get_many(run_dir: PathLike, structure_ids: Sequence[str]) -> list[MoireStructure]:
    """:func:`get` for many ids, in the given order (a few queries instead of one per id
    for SQLite runs that keep their recipes in ``index.sqlite``)."""
    path = index_path(run_dir)
    found: dict[str, MoireStructure] = {}
    if path is not None and path.name == SQLITE_FILENAME:
        with sqlite3.connect(path) as connection:
            if _has_recipes(connection):
                unique = list(dict.fromkeys(structure_ids))
                for start in range(0, len(unique), _IDS_PER_QUERY):
                    chunk = unique[start:start + _IDS_PER_QUERY]
                    marks = ", ".join("?" for _ in chunk)
                    for structure_id, blob in connection.execute(
                            f"SELECT id, recipe FROM {RECIPES_TABLE} WHERE id IN ({marks})", chunk):
                        found[structure_id] = _checked(recipe_from_blob(blob), structure_id)
        connection.close()
    return [found[structure_id] if structure_id in found else get(run_dir, structure_id)
            for structure_id in structure_ids]


def export_recipes(run_dir: PathLike, structure_ids: Optional[Sequence[str]] = None,
                   directory: Optional[PathLike] = None) -> list[Path]:
    """Write the YAML recipes of ``structure_ids`` (default: every structure of the run) to
    ``directory`` (default ``<run_dir>/yamls``) and return their paths.

    For SQLite runs that keep their recipes in ``index.sqlite``: YAML files on demand.

    >>> export_recipes("runs/graphene_80k", find("runs/graphene_80k", max_atoms=1000)["id"])  # doctest: +SKIP
    """
    run_dir = Path(run_dir)
    ids = list(load_index(run_dir)["id"]) if structure_ids is None else list(structure_ids)
    target = Path(directory) if directory is not None else run_dir / YAML_DIRNAME
    paths = []
    for start in range(0, len(ids), _IDS_PER_QUERY):
        paths += [record.to_yaml(target) for record in get_many(run_dir, ids[start:start + _IDS_PER_QUERY])]
    return paths


class RecordList(Sequence[MoireStructure]):
    """The records of a run with the given ids, loaded from the run directory when used.

    ``StackResult.final`` of a streaming (SQLite) run: a run can find far more structures
    than fit in memory. Indexing loads one record, iterating loads them in batches; nothing
    is kept, so each access reads the database again.
    """

    def __init__(self, run_dir: PathLike, ids: Sequence[str]) -> None:
        self.run_dir = Path(run_dir)
        self.ids = list(ids)

    def __len__(self) -> int:
        return len(self.ids)

    @overload
    def __getitem__(self, index: int) -> MoireStructure: ...

    @overload
    def __getitem__(self, index: slice) -> list[MoireStructure]: ...

    def __getitem__(self, index):
        if isinstance(index, slice):
            return get_many(self.run_dir, self.ids[index])
        return get(self.run_dir, self.ids[index])

    def __iter__(self) -> Iterator[MoireStructure]:
        for start in range(0, len(self.ids), _IDS_PER_QUERY):
            yield from get_many(self.run_dir, self.ids[start:start + _IDS_PER_QUERY])

    def __repr__(self) -> str:
        return f"RecordList({str(self.run_dir)!r}, {len(self.ids)} ids)"


@dataclass
class LineageNode:
    """A record together with the lineage trees of its parents."""

    record: MoireStructure
    parents: list["LineageNode"] = field(default_factory=list)

    def roots(self) -> list[MoireStructure]:
        """Level-0 records at the leaves, in stacking order (one per layer)."""
        if not self.parents:
            return [self.record]
        return [root for parent in self.parents for root in parent.roots()]

    def walk(self) -> list[MoireStructure]:
        """All records of the tree, the structure itself first (depth-first, pre-order)."""
        return [self.record] + [record for parent in self.parents for record in parent.walk()]

    def format(self, indent: str = "") -> str:
        """Readable multi-line tree, e.g. for ``print``."""
        record = self.record
        twist = "" if record.twist is None else f"  twist={record.twist:.4f}"
        residual = "" if record.residual is None else f"  residual={record.residual:.2e}"
        lines = [f"{indent}{record.id}  ({record.n_layers} layer{'s' * (record.n_layers > 1)}){twist}{residual}"]
        for parent in self.parents:
            lines.append(parent.format(indent + "    "))
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.format()


def lineage(run_dir: PathLike, structure_id: str) -> LineageNode:
    """The tree of ancestors of ``structure_id`` back to the level-0 roots.

    >>> print(lineage("runs/bto_trilayer_demo", trilayer_id))   # doctest: +SKIP
    bto_3_22.62_36.87_015688  (3 layers)  twist=36.8700  residual=1.33e-04
        bto_2_22.62_1fdb6f  (2 layers)  twist=22.6200  residual=3.39e-05
            bto_1_406932  (1 layer)
            bto_1_406932  (1 layer)
        bto_1_406932  (1 layer)
    """
    cache: dict[str, MoireStructure] = {}

    def load(record_id: str) -> MoireStructure:
        if record_id not in cache:
            cache[record_id] = get(run_dir, record_id)
        return cache[record_id]

    def build(record_id: str) -> LineageNode:
        record = load(record_id)
        return LineageNode(record, [build(parent) for parent in record.parents])

    return build(structure_id)
