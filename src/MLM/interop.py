"""MLM structures for other codes: ASE, pymatgen, and atomate2 / jobflow workflows.

A structure is built exactly as ``mlm write`` builds it (recipe → atoms, checks included)
and handed over with where it came from: every atom carries its layer (stacking order),
the structure carries the MLM id, interface twists, number of layers and residual.

>>> atoms = structure("runs/g5", some_id)                         # ase.Atoms   # doctest: +SKIP
>>> pmg = structure("runs/g5", some_id, fmt="pymatgen")           # needs pymatgen   # doctest: +SKIP

atomate2 (needs ``pip install atomate2``; any Maker — VASP, FHI-aims, CP2K, a machine-learned
force field that runs on a laptop, ...):

>>> from atomate2.vasp.jobs.core import RelaxMaker                                  # doctest: +SKIP
>>> workflow = flow("runs/g5", ids, RelaxMaker(), interlayer_gap=-2.5023)           # doctest: +SKIP
>>> from jobflow import run_locally; run_locally(workflow)                          # doctest: +SKIP

pymatgen and atomate2 are optional (``pip install -e ".[atomate2]"``).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from MLM.build import _build_from_run, default_search_dirs
from MLM.checks import check_built, to_ase
from MLM.structure import PathLike


#: What is attached to every structure handed over (``Atoms.info`` / ``Structure.properties`` /
#: job metadata), so that results can be matched to MLM records.
def provenance(record: Any) -> dict[str, Any]:
    """The MLM facts about a record that travel with its structure."""
    return {
        "mlm_id": record.id,
        "mlm_n_layers": int(record.n_layers),
        "mlm_material": list(record.material),
        "mlm_interface_twists": [float(t) for t in record.interface_twists],
        "mlm_residual": None if record.residual is None else float(record.residual),
        "mlm_max_layer_residual": None if record.worst_layer_residual is None else float(record.worst_layer_residual),
    }


def built_structure(run_dir: PathLike, structure_id: str, interlayer_gap: float = 3.0, vacuum: float = 50.0,
                    search_dirs: Optional[Sequence[PathLike]] = None, check: bool = True, **build_options: Any):
    """The :class:`~MLM.build.BuiltStructure` of one record, as ``mlm write`` builds it.
    ``check``: run the structure checks and raise ``ValueError`` if one fails."""
    dirs = list(search_dirs) if search_dirs is not None else default_search_dirs(run_dir)
    built = _build_from_run(run_dir, structure_id, interlayer_gap, vacuum, dirs,
                            build_options.get("shifts"), build_options.get("poisson_ratios"))
    if check:
        report = check_built(built, search_dirs=dirs)
        if not report.ok:
            raise ValueError(f"{structure_id} failed its checks:\n{report}")
    return built


def to_ase_atoms(built: Any):
    """``ase.Atoms`` with ``tags`` = layer (0 = bottom) and the provenance in ``info``."""
    atoms = to_ase(built)
    atoms.set_tags(built.atoms["layer"].to_numpy(dtype=int))
    atoms.info.update(provenance(built.record))
    return atoms


def to_pymatgen(built: Any):
    """pymatgen ``Structure`` with a ``layer`` site property and the provenance in ``properties``."""
    try:
        from pymatgen.core import Lattice, Structure
    except ImportError as error:  # pragma: no cover
        raise ImportError("needs pymatgen: pip install pymatgen (or pip install -e \".[atomate2]\")") from error
    frame = built.atoms
    structure = Structure(Lattice(built.cell), frame["type"].tolist(), frame[["x", "y", "z"]].to_numpy(),
                          coords_are_cartesian=True,
                          site_properties={"layer": frame["layer"].to_numpy(dtype=int).tolist()},
                          properties=provenance(built.record))
    return structure


def structure(run_dir: PathLike, structure_id: str, fmt: str = "ase", interlayer_gap: float = 3.0,
              vacuum: float = 50.0, **options: Any):
    """One record as ``ase.Atoms`` (``fmt="ase"``) or a pymatgen ``Structure`` (``"pymatgen"``)."""
    if fmt not in ("ase", "pymatgen"):
        raise ValueError(f"fmt must be 'ase' or 'pymatgen', got {fmt!r}")
    built = built_structure(run_dir, structure_id, interlayer_gap, vacuum, **options)
    return to_ase_atoms(built) if fmt == "ase" else to_pymatgen(built)


def flow(run_dir: PathLike, structure_ids: Sequence[str], maker: Any, name: str = "MLM structures",
         interlayer_gap: float = 3.0, vacuum: float = 50.0, **options: Any):
    """A jobflow ``Flow`` with one job of ``maker`` (any atomate2 Maker) per structure; each
    job's metadata holds the structure's provenance (MLM id, twists, ...)."""
    try:
        from jobflow import Flow
    except ImportError as error:  # pragma: no cover
        raise ImportError("needs atomate2 / jobflow: pip install atomate2 "
                          "(or pip install -e \".[atomate2]\")") from error
    jobs = []
    for structure_id in structure_ids:
        built = built_structure(run_dir, structure_id, interlayer_gap, vacuum, **options)
        job = maker.make(to_pymatgen(built))
        job.name = f"{getattr(job, 'name', 'job')} {structure_id}"
        job.update_metadata(provenance(built.record))
        jobs.append(job)
    return Flow(jobs, name=name)
