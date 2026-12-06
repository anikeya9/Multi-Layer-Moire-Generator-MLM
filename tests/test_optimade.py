"""Layers from OPTIMADE databases (:mod:`MLM.optimade`), offline: real entries saved in
``tests/data/optimade_entries.json`` (MC2D MoS2, 2DMatpedia graphene, an MC3D bulk crystal),
synthetic awkward cells, and the network calls replaced by stubs. Set
``MLM_NETWORK_TESTS=1`` to also query the live databases.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from MLM import optimade
from MLM.cli import main
from MLM.exact_scan import root_lattice
from MLM.structure import MoireStructure, read_primitive

ENTRIES = json.loads(Path("tests/data/optimade_entries.json").read_text())


def entry(name):
    data = ENTRIES[name]
    return optimade.Entry(data["provider"], data["id"], data["attributes"], data["url"])


def nearest_distance(atoms):
    """Shortest interatomic distance with periodic images in the plane."""
    from ase.neighborlist import neighbor_list

    i, j, d = neighbor_list("ijd", atoms, 4.0)
    return float(d.min())


def test_formulas_in_optimade_order():
    assert optimade.optimade_formula("WSe2") == "Se2W"
    assert optimade.optimade_formula("Mo2S4") == "MoS2"
    assert optimade.optimade_formula("NB") == "BN"
    with pytest.raises(ValueError, match="formula"):
        optimade.optimade_formula("mos2")


@pytest.mark.parametrize("name, symbols, a", [("mc2d_MoS2", ["Mo", "S", "S"], 3.1867),
                                              ("2dmatpedia_graphene", ["C", "C"], 2.4650)])
def test_database_layers_become_mlm_layers(tmp_path, name, symbols, a):
    record = entry(name)
    assert record.is_layer
    original = optimade.entry_to_atoms(record.attributes)
    layer = optimade.layer_atoms(record.attributes)
    cell = np.asarray(layer.cell)
    assert np.allclose(cell[:2, 2], 0) and np.allclose(cell[2, :2], 0) and abs(cell[0, 1]) < 1e-12  # MLM axes
    assert layer.get_chemical_symbols() == symbols
    assert np.isclose(np.linalg.norm(cell[0]), a, atol=1e-4)
    assert nearest_distance(layer) == pytest.approx(nearest_distance(original), abs=1e-9)
    z = layer.positions[:, 2]
    assert (z.min() + z.max()) / 2 == pytest.approx(cell[2, 2] / 2)  # centred in c
    path = optimade.write_layer(record, tmp_path / f"{name}.vasp", vacuum=15.0)
    assert path.read_text().splitlines()[0].startswith(f"{record.formula} from OPTIMADE {record.provider}:{record.id}")
    loaded = read_primitive(str(path))
    assert loaded["cell"][2, 2] == pytest.approx(z.max() - z.min() + 15.0)
    structure = MoireStructure.from_poscar(str(path), "layer")
    assert root_lattice(loaded["in_plane"]) is not None  # hexagonal: the exact integer search applies
    assert structure.angle_between_vectors == pytest.approx(120.0)


def test_bulk_crystals_and_disorder_are_refused():
    bulk = entry("mc3d_MoS2_bulk")
    assert not bulk.is_layer
    with pytest.raises(ValueError, match="not a layer"):
        optimade.layer_atoms(bulk.attributes)
    disordered = dict(entry("mc2d_MoS2").attributes)
    disordered["species"] = [{"name": "Mo", "chemical_symbols": ["Mo", "W"], "concentration": [0.5, 0.5]},
                             {"name": "S", "chemical_symbols": ["S"], "concentration": [1.0]}]
    with pytest.raises(ValueError, match="single element"):
        optimade.entry_to_atoms(disordered)


def test_awkward_cells():
    """Non-periodic axis first, a rotated cell, a slanted c and a layer split across the cell boundary."""
    base = optimade.layer_atoms(entry("mc2d_MoS2").attributes)
    rotation = np.array([[0.6, 0.0, 0.8], [0.0, 1.0, 0.0], [-0.8, 0.0, 0.6]])  # any proper rotation
    a, b, c = np.asarray(base.cell)
    c_slanted = c + 0.3 * a  # the database may store c not perpendicular to the layer
    positions = base.positions.copy()
    positions[0, 2] += c[2]  # one atom shifted by a full c: the layer now straddles the boundary
    attributes = {
        "lattice_vectors": (np.array([c_slanted, a, b]) @ rotation.T).tolist(),  # non-periodic axis first
        "cartesian_site_positions": (positions @ rotation.T).tolist(),
        "species_at_sites": base.get_chemical_symbols(),
        "species": [{"name": s, "chemical_symbols": [s], "concentration": [1.0]} for s in ("Mo", "S")],
        "dimension_types": [0, 1, 1],
    }
    layer = optimade.layer_atoms(attributes, vacuum=20.0)
    cell = np.asarray(layer.cell)
    assert np.allclose(cell[:2, 2], 0) and np.allclose(cell[2, :2], 0)
    assert np.isclose(abs(np.linalg.det(cell[:2, :2])), abs(np.linalg.det(np.asarray(base.cell)[:2, :2])))
    z = layer.positions[:, 2]
    base_z = base.positions[:, 2]
    assert z.max() - z.min() == pytest.approx(base_z.max() - base_z.min())  # one slab again
    assert cell[2, 2] == pytest.approx(z.max() - z.min() + 20.0)
    assert nearest_distance(layer) == pytest.approx(nearest_distance(base), abs=1e-9)


def test_search_builds_the_query_and_reads_entries(monkeypatch):
    seen = []

    def fake_get(url, timeout):
        seen.append(url)
        data = ENTRIES["mc2d_MoS2"]
        return {"data": [{"id": data["id"], "attributes": data["attributes"]}]}

    monkeypatch.setattr(optimade, "_get", fake_get)
    found = optimade.search("mc2d", formula="S2Mo", filter="nsites<10")
    assert len(found) == 1 and found[0].formula == "MoS2" and found[0].is_layer
    assert seen[0].startswith(optimade.PROVIDERS["mc2d"] + "/v1/structures?")
    assert "MoS2" in seen[0] and "nsites%3C10" in seen[0]
    with pytest.raises(ValueError, match="unknown provider"):
        optimade.search("nowhere", formula="C")


def test_cli_fetch(monkeypatch, tmp_path, capsys):
    data = ENTRIES["2dmatpedia_graphene"]
    monkeypatch.setattr(optimade, "_get",
                        lambda url, timeout: {"data": [{"id": data["id"], "attributes": data["attributes"]}]})
    out = tmp_path / "graphene.vasp"
    assert main(["fetch", "2dmatpedia", "--formula", "C", "--out", str(out)]) == 0
    assert "2dm-3993" in capsys.readouterr().out and out.exists()
    assert len(read_primitive(str(out))["coords"]) == 2


@pytest.mark.skipif(not os.environ.get("MLM_NETWORK_TESTS"), reason="set MLM_NETWORK_TESTS=1 to query live databases")
def test_live_databases(tmp_path):
    for provider, formula in (("mc2d", "MoS2"), ("2dmatpedia", "C")):
        found = [e for e in optimade.search(provider, formula=formula, limit=5) if e.is_layer]
        assert found
        MoireStructure.from_poscar(str(optimade.write_layer(found[0], tmp_path / f"{provider}.vasp")), formula)
