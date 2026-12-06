""".eln export for electronic lab notebooks (:mod:`MLM.eln`): the archive follows the ELN
file format 1.2 (RO-Crate 1.2) — checked here rule by rule — and holds what it says it holds.

(It also passes ``rocrate-validator`` with the ro-crate-1.2 profile, no REQUIRED issue, and
the ELN Consortium's JSON schema; those packages are not needed to run these tests.)
"""

import hashlib
import json
import zipfile

import pandas as pd
import pytest

from MLM.cli import main
from MLM.eln import ELN_SPEC, RO_CRATE, export_eln
from MLM.structure import MoireStructure

RUN = "examples/runs/graphene_5layer"
GAP = -2.5023


@pytest.fixture(scope="module")
def ids():
    table = pd.read_csv(f"{RUN}/index.csv")
    return list(table[(table.n_layers == 5) & (table.n_atoms < 200)]["id"])[:2]


@pytest.fixture(scope="module")
def archive(tmp_path_factory, ids):
    out = tmp_path_factory.mktemp("eln") / "graphene.eln"
    return export_eln(RUN, ids, out, interlayer_gap=GAP, lammps=True, author="Test Person",
                      orcid="0000-0002-1825-0097", affiliation="Test Lab",
                      license_url="https://creativecommons.org/licenses/by/4.0/")


def read(archive):
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        roots = {name.split("/")[0] for name in names}
        assert roots == {"graphene"}  # one folder, named like the archive
        files = {name[len("graphene/"):]: z.read(name) for name in names}
    return json.loads(files.pop("ro-crate-metadata.json")), files


def test_archive_follows_the_eln_file_format(archive, ids):
    metadata, files = read(archive)
    assert metadata["@context"] == f"{RO_CRATE}/context"
    graph = {node["@id"]: node for node in metadata["@graph"]}
    assert len(graph) == len(metadata["@graph"])  # no duplicate ids
    descriptor, root = graph["ro-crate-metadata.json"], graph["./"]
    assert descriptor["about"] == {"@id": "./"} and descriptor["conformsTo"] == {"@id": RO_CRATE}
    assert {ref["@id"] for ref in root["conformsTo"]} == {RO_CRATE, ELN_SPEC}
    assert all("Profile" in graph[ref["@id"]]["@type"] for ref in root["conformsTo"])
    assert graph[descriptor["sdPublisher"]["@id"]]["@type"] == "Organization"
    root_parts = {ref["@id"] for ref in root["hasPart"]}
    for node in metadata["@graph"]:
        for ref in node.get("hasPart", []):
            assert ref["@id"] in graph and ref["@id"] in root_parts  # everything to import is listed by the root
        if node.get("@type") == "File":
            data = files[node["@id"][2:]]
            assert node["contentSize"] == str(len(data)) and node["sha256"] == hashlib.sha256(data).hexdigest()
            assert node["name"] and node["encodingFormat"]
        if node.get("@type") == "Dataset" and node["@id"] != "./":
            assert node["name"] and graph[node["author"]["@id"]]["@type"] == "Person"
            assert isinstance(node.get("keywords", ""), str)
        if node.get("@type") == "PropertyValue":
            assert node["propertyID"].startswith("https://") and "value" in node
    assert graph["https://orcid.org/0000-0002-1825-0097"]["affiliation"] == {"@id": "#affiliation"}
    assert {f"./{i}/" for i in ids} | {"./run/"} <= root_parts
    assert set(files) == {path[2:] for path in root_parts if not path.endswith("/")}  # every file described


def test_entries_hold_the_structures(archive, ids):
    metadata, files = read(archive)
    graph = {node["@id"]: node for node in metadata["@graph"]}
    for structure_id in ids:
        record = MoireStructure.from_yaml_text(files[f"{structure_id}/{structure_id}.yaml"].decode())
        assert record.id == structure_id
        poscar = files[f"{structure_id}/{structure_id}.vasp"].decode().splitlines()
        assert int(sum(map(int, poscar[6].split()))) == int(graph[f"#{structure_id}-n_atoms"]["value"])
        assert files[f"{structure_id}/checks.txt"].decode().startswith("checks passed")
        twists = [graph[f"#{structure_id}-twists.{k}"]["value"] for k in range(1, 5)]
        assert twists == pytest.approx(record.interface_twists, abs=1e-8)
        assert f"{structure_id}/{structure_id}.lammps" in files
    assert {"run/stack_spec.yaml", "run/run_info.yaml", "run/index.csv"} <= set(files)
    index = files["run/index.csv"].decode()
    assert all(structure_id in index for structure_id in ids)


def test_refusals(tmp_path, ids):
    with pytest.raises(ValueError, match=".eln"):
        export_eln(RUN, ids, tmp_path / "x.zip")
    with pytest.raises(ValueError, match="failed its checks"):
        export_eln(RUN, ids, tmp_path / "x.eln", interlayer_gap=-5.0)
    with pytest.raises(ValueError, match="no structures"):
        export_eln(RUN, [], tmp_path / "x.eln")


def test_cli_eln(tmp_path):
    out = tmp_path / "small.eln"
    assert main(["eln", RUN, "--n-layers", "5", "--max-atoms", "200", "--limit", "3", "--gap", str(GAP),
                 "--out", str(out)]) == 0
    metadata, files = read_named(out, "small")
    datasets = [n for n in metadata["@graph"] if n.get("@type") == "Dataset" and n["@id"] not in ("./", "./run/")]
    assert len(datasets) == 3


def read_named(archive, folder):
    with zipfile.ZipFile(archive) as z:
        return json.loads(z.read(f"{folder}/ro-crate-metadata.json")), z.namelist()
