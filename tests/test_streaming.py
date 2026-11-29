"""Streaming SQLite store: rows and recipes written to index.sqlite as a run goes on.

Every check compares with the CSV store (one YAML file per recipe), which is unchanged:
the same index table, the same records, the same final stacks, byte-identical YAML files
when exported, and resume / stop / a new run in the same directory behave the same.
"""

import sqlite3

import numpy as np
import pandas as pd
import pytest
from conftest import GRAPHENE_POSCAR

from MLM import index
from MLM.cli import main
from MLM.commensurate import hexagonal_twists
from MLM.index import RecordList, RunStore, export_recipes, find, get, get_many, lineage, load_index
from MLM.search import Filters, SearchParams, SearchSchedule, build_stack, stack_atoms_per_area
from MLM.structure import MoireStructure

MAX_ATOMS = 400
N_LAYERS = 4


@pytest.fixture
def graphene():
    return MoireStructure.from_poscar(GRAPHENE_POSCAR, "graphene")


def run(graphene, run_dir, **options):
    cells = MAX_ATOMS / stack_atoms_per_area([graphene] * N_LAYERS) / abs(np.linalg.det(graphene.lattice_vectors))
    params = SearchParams(degmin=0.5, degmax=59.5, goodangles=(60.0,), include_axes=True, dtol=1e-6,
                          n_step=10, n_limit=200, twists=tuple(hexagonal_twists(cells, 0.5, 59.5)))
    filters = Filters(max_residual=1e-3, max_layer_residual=1e-3)
    return build_stack([graphene] * N_LAYERS, SearchSchedule(params), filters,
                       run_dir=run_dir, max_atoms=MAX_ATOMS, log=None, **options)


@pytest.fixture
def csv_run(graphene, tmp_path):
    return run(graphene, tmp_path / "csv")


def without_path(table):
    return table.drop(columns=["path"]).reset_index(drop=True)


def test_sqlite_run_equals_csv_run(graphene, tmp_path, csv_run):
    result = run(graphene, tmp_path / "db", index_format="sqlite")
    db, csv = tmp_path / "db", tmp_path / "csv"
    assert not (db / index.YAML_DIRNAME).exists()  # no YAML files
    assert (db / index.SQLITE_FILENAME).exists() and not (db / index.INDEX_FILENAME).exists()
    table = load_index(db)
    assert len(table) > 20 and (table["path"] == "").all()
    pd.testing.assert_frame_equal(without_path(table), without_path(load_index(csv)), check_dtype=False)
    for kwargs in ({"n_layers": N_LAYERS}, {"passed_filter": True, "max_atoms": 300}, {}):
        assert list(find(db, **kwargs)["id"]) == list(find(csv, **kwargs)["id"])
    ids = list(table["id"])
    assert get_many(db, ids) == get_many(csv, ids) == [get(csv, i) for i in ids]
    assert str(lineage(db, ids[-1])) == str(lineage(csv, ids[-1]))
    assert isinstance(result.final, RecordList) and isinstance(csv_run.final, list)
    assert [r.id for r in result.final] == [r.id for r in csv_run.final]
    assert result.final[0] == csv_run.final[0] and result.final[1:3] == csv_run.final[1:3]


def test_export_recipes_gives_the_csv_runs_files(graphene, tmp_path, csv_run):
    run(graphene, tmp_path / "db", index_format="sqlite")
    paths = export_recipes(tmp_path / "db")
    csv_files = sorted((tmp_path / "csv" / index.YAML_DIRNAME).glob("*.yaml"))
    assert len(paths) == len(csv_files)
    for path in csv_files:
        assert (tmp_path / "db" / index.YAML_DIRNAME / path.name).read_bytes() == path.read_bytes()
    chosen = list(find(tmp_path / "db", n_layers=2)["id"])[:3]
    assert len(export_recipes(tmp_path / "db", chosen, tmp_path / "some")) == 3
    assert main(["export", str(tmp_path / "db"), "--n-layers", str(N_LAYERS), "--out", str(tmp_path / "cli")]) == 0
    assert len(list((tmp_path / "cli").glob("*.yaml"))) == len(find(tmp_path / "db", n_layers=N_LAYERS))


def test_sqlite_with_yaml_files_and_small_batches(graphene, tmp_path, csv_run, monkeypatch):
    monkeypatch.setattr(index, "SQLITE_BATCH", 7)
    run(graphene, tmp_path / "db", index_format="sqlite", yaml_files=True)
    table = load_index(tmp_path / "db")
    assert (table["path"] == load_index(tmp_path / "csv")["path"]).all()
    for path in (tmp_path / "csv" / index.YAML_DIRNAME).glob("*.yaml"):
        assert (tmp_path / "db" / index.YAML_DIRNAME / path.name).read_bytes() == path.read_bytes()
    with pytest.raises(ValueError, match="yaml_files=False"):
        RunStore(tmp_path / "x", index_format="csv", yaml_files=False)


@pytest.mark.parametrize("stop_after", [3, 40])
def test_stopped_sqlite_run_resumes_to_the_same_result(graphene, tmp_path, csv_run, stop_after):
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] > stop_after

    first = run(graphene, tmp_path / "db", index_format="sqlite", should_stop=stop)
    assert first.status == "stopped"
    again = run(graphene, tmp_path / "db", index_format="sqlite", resume=True)
    assert again.status == "finished"
    assert [r.id for r in again.final] == [r.id for r in csv_run.final]
    pd.testing.assert_frame_equal(without_path(load_index(tmp_path / "db")),
                                  without_path(load_index(tmp_path / "csv")), check_dtype=False)


def test_new_sqlite_run_replaces_the_old_one(graphene, tmp_path):
    db = tmp_path / "db"
    run(graphene, db, index_format="sqlite")
    with sqlite3.connect(db / index.SQLITE_FILENAME) as connection:
        connection.execute(f"INSERT INTO {index.SQLITE_TABLE} (id) VALUES ('left_over')")
    connection.close()
    run(graphene, db, index_format="sqlite")
    assert "left_over" not in set(load_index(db)["id"])


def test_get_reads_old_sqlite_runs_from_yaml_files(tmp_path, csv_run):
    """An index.sqlite written by write_index (v0.2: no recipes table) still points to YAML files."""
    csv = tmp_path / "csv"
    rows = load_index(csv).to_dict(orient="records")
    (csv / index.INDEX_FILENAME).unlink()
    index.write_index(csv, rows, index_format="sqlite")
    some = rows[-1]["id"]
    assert get(csv, some) == csv_run.final[-1] or get(csv, some).id == some
    assert get_many(csv, [some, rows[0]["id"]])[0].id == some


def test_json_recipes_give_the_same_yaml_files():
    """index.sqlite keeps recipes as JSON: read back, every record (shipped examples, strained
    and elastic ones) equals the original and writes the same YAML file."""
    from pathlib import Path

    from MLM.search import find_candidates
    from MLM.strain import Elastic

    records = [MoireStructure.from_yaml(path) for path in sorted(Path("examples/runs").glob("**/yamls/*.yaml"))]
    pto = MoireStructure.from_poscar("moire_structures/PTO_STO/pto_tetra_monolayer.vasp", "pto")
    sto = MoireStructure.from_poscar("moire_structures/PTO_STO/STO_centered_unit_cell_cubic_monolayer.vasp", "sto")
    near_zero = SearchParams(degmin=-1.0, degmax=1.0, degstep=0.1)
    strained = find_candidates(pto, sto, near_zero, strain_limits=(0.5, 0.5),
                               layer_elastic=[Elastic(young=150.0, poisson=0.3), Elastic(young=120.0, poisson=0.25)])
    assert strained and strained[0].is_strained and strained[0].strain_energy is not None
    records += strained
    assert len(records) > 500
    for record in records:
        again = MoireStructure.from_json_text(record.to_json_text())
        assert again == record and again.id == record.id
        assert again.to_yaml_text() == record.to_yaml_text()
