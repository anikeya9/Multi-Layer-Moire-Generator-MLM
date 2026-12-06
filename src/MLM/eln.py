"""Export structures to an electronic lab notebook: the ``.eln`` file format.

The ``.eln`` format of the ELN Consortium (https://github.com/TheELNConsortium/TheELNFileFormat,
version 1.2+20260923, built on RO-Crate 1.2) is a zip archive that eLabFTW, Chemotion,
Kadi4Mat, RSpace, SampleDB, PASTA, OpenSemanticLab and others import. Each structure becomes
one entry (a ``Dataset``) with

- ``<id>.vasp`` — the structure, built and checked as by ``mlm write`` (optionally also LAMMPS);
- ``<id>.yaml`` — its MLM recipe (everything needed to rebuild it);
- ``checks.txt`` — the report of the structure checks;
- its key numbers as ``variableMeasured`` properties: layers, materials, atoms, interface
  twists, cell area and lengths, residuals, strain;

and a ``run`` entry holds the job (``stack_spec.yaml``), ``run_info.yaml`` and the index rows
of the exported structures.

>>> export_eln("runs/g5", ids, "g5.eln", author="A. Researcher", orcid="0000-0000-0000-0000")   # doctest: +SKIP
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from MLM import __version__
from MLM.build import _build_from_run, default_search_dirs, write_built
from MLM.checks import check_built
from MLM.index import load_index
from MLM.structure import PathLike

RO_CRATE = "https://w3id.org/ro/crate/1.2"
ELN_SPEC = "https://purl.archive.org/purl/elnconsortium/eln-spec/1.2+20260923"
MLM_URL = "https://github.com/anikeya9/Multi-Layer-Moire-Generator-MLM"
#: Where the meaning of each exported property is documented (the index columns).
PROPERTY_DOCS = f"{MLM_URL}/blob/master/docs/TUTORIAL.md"

FORMATS = {".vasp": ("text/plain", "VASP POSCAR of the structure"),
           ".lammps": ("text/plain", "LAMMPS data file of the structure"),
           ".yaml": ("application/yaml", "MLM recipe: everything needed to rebuild the structure"),
           ".txt": ("text/plain", "report of the structure checks"),
           ".csv": ("text/csv", "MLM index rows of the exported structures")}


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


class _Crate:
    """The files and the metadata graph of one .eln archive, built in memory."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}  # path inside the root folder -> bytes
        self.graph: list[dict[str, Any]] = []
        self.root_parts: list[dict[str, str]] = []

    def add_file(self, path: str, data: bytes, dataset: dict[str, Any], description: Optional[str] = None) -> None:
        self.files[path] = data
        media, default = FORMATS.get(Path(path).suffix, ("application/octet-stream", "file"))
        node_id = f"./{path}"
        self.graph.append({"@id": node_id, "@type": "File", "name": Path(path).name,
                           "description": description or default, "encodingFormat": media,
                           "contentSize": str(len(data)),
                           "sha256": hashlib.sha256(data).hexdigest()})
        dataset["hasPart"].append({"@id": node_id})
        self.root_parts.append({"@id": node_id})  # the spec: everything to import is listed by the root

    def add_dataset(self, folder: str, **properties: Any) -> dict[str, Any]:
        node = {"@id": f"./{folder}/", "@type": "Dataset", **properties, "hasPart": []}
        self.graph.append(node)
        self.root_parts.append({"@id": node["@id"]})
        return node


def _property(record_id: str, name: str, value: Any, unit: Optional[str] = None,
              description: Optional[str] = None) -> dict[str, Any]:
    node = {"@id": f"#{record_id}-{name}", "@type": "PropertyValue", "propertyID": f"{PROPERTY_DOCS}#{name}",
            "name": name, "value": value}
    if unit:
        node["unitText"] = unit
    if description:
        node["description"] = description
    return node


def _properties(record: Any, n_atoms: int, gap: float, vacuum: float) -> list[dict[str, Any]]:
    rid = record.id
    a1, a2 = (np.asarray(v, dtype=float) for v in record.lattice_vectors)
    props = [
        _property(rid, "n_layers", int(record.n_layers)),
        _property(rid, "materials", ", ".join(record.material), description="bottom to top"),
        _property(rid, "n_atoms", int(n_atoms)),
        _property(rid, "cell_area", round(float(record.cell_area), 6), "Å²"),
        _property(rid, "a1_length", round(float(np.linalg.norm(a1)), 6), "Å"),
        _property(rid, "a2_length", round(float(np.linalg.norm(a2)), 6), "Å"),
        _property(rid, "angle_between_vectors", round(float(record.angle_between_vectors), 6), "°"),
        _property(rid, "interlayer_gap", float(gap), "Å", "gap used to build the structure file"),
        _property(rid, "vacuum", float(vacuum), "Å"),
    ]
    for index, twist in enumerate(record.interface_twists, start=1):
        props.append(_property(rid, f"twists.{index}", round(float(twist), 9), "°", f"layer {index} to {index + 1}"))
    optional = (("residual", record.residual, "Å"), ("max_layer_residual", record.worst_layer_residual, "Å"),
                ("max_strain", record.max_strain, "%"), ("strain_energy", record.strain_energy, "meV/Å²"))
    for name, value, unit in optional:
        if value is not None:
            props.append(_property(rid, name, float(value), unit))
    return props


def export_eln(run_dir: PathLike, structure_ids: Sequence[str], out: PathLike, interlayer_gap: float = 3.0,
               vacuum: float = 20.0, lammps: bool = False, author: Optional[str] = None, orcid: Optional[str] = None,
               affiliation: Optional[str] = None, license_url: Optional[str] = None,
               title: Optional[str] = None) -> Path:
    """Write ``structure_ids`` of ``run_dir`` to the ``.eln`` archive ``out``; returns its path.

    Every structure is built and checked (a failed check raises ``ValueError``: fix the gap or
    the selection rather than archiving a broken file). ``author`` (and ``orcid``) become the
    author of every entry; ``license_url`` (e.g. https://creativecommons.org/licenses/by/4.0/)
    the licence of the archive; ``affiliation`` the author's organisation.
    """
    run_dir, out = Path(run_dir), Path(out)
    if out.suffix != ".eln":
        raise ValueError(f"the archive must end in .eln, got {out.name}")
    ids = list(dict.fromkeys(structure_ids))
    if not ids:
        raise ValueError("no structures to export")
    created = _now()
    crate = _Crate()
    search_dirs = default_search_dirs(run_dir)
    people: list[dict[str, Any]] = []
    author_ref = None
    if author:
        person: dict[str, Any] = {"@id": f"https://orcid.org/{orcid}" if orcid else "#author", "@type": "Person",
                                  "name": author}
        if affiliation:
            people.append({"@id": "#affiliation", "@type": "Organization", "name": affiliation})
            person["affiliation"] = {"@id": "#affiliation"}
        people.append(person)
        author_ref = {"@id": person["@id"]}

    for structure_id in ids:
        built = _build_from_run(run_dir, structure_id, interlayer_gap, vacuum, search_dirs, None, None)
        report = check_built(built, search_dirs=search_dirs)
        if not report.ok:
            raise ValueError(f"{structure_id} failed its checks (not exported):\n{report}")
        record = built.record
        twists = ", ".join(f"{t:.2f}°" for t in record.interface_twists)
        materials = "/".join(dict.fromkeys(record.material))
        name = f"{record.n_layers}-layer {materials} moiré, twists {twists}" if twists else f"{materials} layer"
        props = _properties(record, len(built.atoms), interlayer_gap, vacuum)
        dataset = crate.add_dataset(
            structure_id, name=name, identifier=structure_id, dateCreated=created, genre="simulation structure",
            description=(f"Commensurate supercell from MLM {__version__}: {len(built.atoms)} atoms, cell "
                         f"{record.cell_area:.2f} Å², interface twists (bottom to top) {twists or 'none'}."),
            keywords=", ".join(["moiré", "twisted multilayer", "commensurate supercell",
                                *dict.fromkeys(record.material)]),
            variableMeasured=[{"@id": prop["@id"]} for prop in props],
            **({"author": author_ref} if author_ref else {}))
        crate.graph.extend(props)
        with io.StringIO() as _:
            pass
        poscar = _written(built, "vasp")
        crate.add_file(f"{structure_id}/{structure_id}.vasp", poscar, dataset)
        if lammps:
            crate.add_file(f"{structure_id}/{structure_id}.lammps", _written(built, "lammps"), dataset)
        crate.add_file(f"{structure_id}/{structure_id}.yaml", record.to_yaml_text().encode("utf-8"), dataset)
        crate.add_file(f"{structure_id}/checks.txt", (str(report) + "\n").encode("utf-8"), dataset)

    run = crate.add_dataset("run", name=f"MLM run {run_dir.name}", dateCreated=created, genre="simulation job",
                            description="The job that produced these structures and how it ran.",
                            **({"author": author_ref} if author_ref else {}))
    for name in ("stack_spec.yaml", "run_info.yaml"):
        if (run_dir / name).exists():
            what = "the job (stack spec)" if name == "stack_spec.yaml" else "versions, timings and steps of the run"
            crate.add_file(f"run/{name}", (run_dir / name).read_bytes(), run, what)
    table = load_index(run_dir)
    rows = table[table["id"].isin(ids)]
    buffer = io.StringIO()
    rows.to_csv(buffer, index=False, quoting=csv.QUOTE_MINIMAL)
    crate.add_file("run/index.csv", buffer.getvalue().encode("utf-8"), run)

    publisher = {"@id": MLM_URL, "@type": "Organization", "name": "MLM — Multi-Layer Moiré", "url": MLM_URL}
    root: dict[str, Any] = {
        "@id": "./", "@type": "Dataset", "conformsTo": [{"@id": RO_CRATE}, {"@id": ELN_SPEC}],
        "name": title or out.name, "datePublished": created,
        "description": f"{len(ids)} structure(s) of the MLM run {run_dir.name}, exported by MLM {__version__}.",
        "publisher": author_ref or {"@id": MLM_URL},
        "hasPart": crate.root_parts,
    }
    profiles = [{"@id": RO_CRATE, "@type": ["CreativeWork", "Profile"], "name": "RO-Crate Metadata Specification 1.2",
                 "version": "1.2"},
                {"@id": ELN_SPEC, "@type": ["CreativeWork", "Profile"], "name": "ELN file format",
                 "version": "1.2+20260923"}]
    graph = [{"@id": "ro-crate-metadata.json", "@type": "CreativeWork", "about": {"@id": "./"},
              "conformsTo": {"@id": RO_CRATE}, "dateCreated": created, "sdPublisher": {"@id": MLM_URL}},
             root, publisher, *profiles, *people]
    if license_url:
        root["license"] = {"@id": license_url}
        graph.append({"@id": license_url, "@type": "CreativeWork", "name": license_url,
                      "description": f"The licence of this archive: {license_url}"})
    graph += crate.graph
    metadata = json.dumps({"@context": f"{RO_CRATE}/context", "@graph": graph}, indent=1, ensure_ascii=False)

    out.parent.mkdir(parents=True, exist_ok=True)
    folder = out.stem  # the spec: one folder, named like the archive
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{folder}/ro-crate-metadata.json", metadata)
        for path, data in crate.files.items():
            archive.writestr(f"{folder}/{path}", data)
    return out


def _written(built: Any, fmt: str) -> bytes:
    """The bytes ``mlm write`` would write for ``built``."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = write_built(built, fmt, Path(tmp) / f"structure.{fmt}")
        return path.read_bytes()
