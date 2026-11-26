"""Adaptive n range (n_step / n_limit), atom budget (max_cell_area / max_atoms), exact twists.

The checks compare the adaptive search with a fixed box scanned in one go: the same
records (ids are content hashes, so equal ids = equal structures), and nothing within
the budget missed when the box is much larger than the adaptive one.
"""

from dataclasses import replace

import numpy as np
import pytest
import yaml
from conftest import GRAPHENE_POSCAR

from MLM import fastscan
from MLM.commensurate import hexagonal_twists
from MLM.search import (
    Filters,
    SearchParams,
    SearchSchedule,
    build_stack,
    cells_have_equal_sides,
    find_candidates,
    shortest_vector_length,
    stack_atoms_per_area,
)
from MLM.structure import MoireStructure


@pytest.fixture
def graphene():
    return MoireStructure.from_poscar(GRAPHENE_POSCAR, "graphene")


def cell_area(record):
    return abs(np.linalg.det(record.lattice_vectors))


def exact(max_cells, **overrides):
    """Bilayer-graphene search at the exact twists up to ``max_cells`` cells, no per-angle cap."""
    params = SearchParams(degmin=0.5, degmax=59.5, degstep=0.001, dtol=1e-6, goodangles=(60.0,),
                          include_axes=True, max_matches_per_angle=None,
                          twists=tuple(hexagonal_twists(max_cells, 0.5, 59.5)))
    return replace(params, **overrides)


def ids(records):
    return sorted(record.id for record in records)


# --- building blocks ------------------------------------------------------------------
def test_shells_cover_the_box_exactly_once():
    parts = [fastscan.shell_points((-4, 4), None, True), fastscan.shell_points((-7, 8), (-4, 4), True)]
    union = np.hstack(parts)
    box = fastscan.lattice_points(-7, 8, True)
    assert union.shape == box.shape
    assert {tuple(p) for p in union.T} == {tuple(p) for p in box.T}


def test_cap_of_shell_union_equals_cap_of_box():
    A = np.array([[2.46, 1.23], [0.0, 2.1304]])
    angles = np.arange(21.0, 22.5, 0.01)
    box = fastscan.scan_points(A, A, angles, 5e-4, fastscan.lattice_points(-12, 12), 5)
    rows = []
    for inner, outer in ((None, (-4, 4)), ((-4, 4), (-8, 8)), ((-8, 8), (-12, 12))):
        rows += fastscan.scan_points(A, A, angles, 5e-4, fastscan.shell_points(outer, inner), None)
    assert fastscan.cap_per_angle(rows, 5) == box


def test_shortest_vector_and_equal_sides(graphene, bto_root):
    assert shortest_vector_length(np.array([[3.0, 0.0], [10.0, 1.0]])) == pytest.approx(2 ** 0.5)  # (1, 1)
    a = np.linalg.norm(graphene.lattice_vectors[0])
    assert shortest_vector_length(graphene.lattice_vectors) == pytest.approx(a)
    assert cells_have_equal_sides(graphene, graphene, SearchParams(goodangles=(60.0,)))
    assert cells_have_equal_sides(bto_root, bto_root, SearchParams(goodangles=(90.0,)))
    assert not cells_have_equal_sides(graphene, graphene, SearchParams(goodangles=(90.0,)))  # rectangles
    assert not cells_have_equal_sides(graphene, bto_root, SearchParams(goodangles=(60.0,)))
    assert not cells_have_equal_sides(graphene, graphene, SearchParams(goodangles=(60.0,), keep_supercells=True))


@pytest.mark.parametrize("bad", [
    {"n_step": 5},                                   # n_limit missing
    {"n_limit": 50},                                 # n_step missing
    {"n_step": 0, "n_limit": 50},
    {"n_step": 5, "n_limit": 5, "nmin": -10, "nmax": 10},  # limit smaller than the start box
    {"max_cell_area": 0.0},
    {"scanner": "match", "n_step": 5, "n_limit": 50},
    {"scanner": "match", "twists": (21.79,)},
])
def test_invalid_adaptive_params(bad):
    with pytest.raises(ValueError):
        SearchParams(**bad)


def test_twists_in_window():
    params = SearchParams(degmin=20.0, degmax=40.0, twists=[38.21, 13.17, 21.79])
    assert params.twists == (13.17, 21.79, 38.21)
    assert params.twists_in_window().tolist() == [21.79, 38.21]
    assert params.estimated_cost() == 2 * 19 * 19


# --- adaptive search against a fixed box ----------------------------------------------
def test_smallest_mode_equals_fixed_box_and_finds_the_smallest_cell(graphene):
    params = exact(60, nmin=-2, nmax=2, n_step=2, n_limit=40)
    adaptive = find_candidates(graphene, graphene, params)
    box = adaptive[0].search_box
    assert box["stopped_by"] == "smallest" and all(r.search_box == box for r in adaptive)
    assert box["nmax"] > 2  # it had to grow
    fixed = find_candidates(graphene, graphene, replace(params, nmin=box["nmin"], nmax=box["nmax"],
                                                        n_step=None, n_limit=None))
    assert ids(adaptive) == ids(fixed)  # same records, and search_box is not part of the id
    assert all(r.search_box is None for r in fixed)
    truth = find_candidates(graphene, graphene, replace(params, nmin=-40, nmax=40, n_step=None, n_limit=None))
    assert min(map(cell_area, adaptive)) == pytest.approx(min(map(cell_area, truth)))


@pytest.mark.parametrize("goodangle, big", [(60.0, 30), (90.0, 60)])
def test_budget_mode_finds_every_cell_within_the_budget(graphene, goodangle, big):
    """60°: equal-sided cells (tight bound); 90° on a hexagonal lattice: rectangles (general bound)."""
    max_cells = 40
    budget = max_cells * cell_area(graphene)
    params = exact(max_cells, goodangles=(goodangle,), max_cell_area=budget, n_step=10, n_limit=200)
    adaptive = find_candidates(graphene, graphene, params)
    box = adaptive[0].search_box
    assert box["stopped_by"] == "budget" and box["nmax"] < big
    assert all(cell_area(r) <= budget * (1 + 1e-9) for r in adaptive)
    fixed = find_candidates(graphene, graphene, replace(params, nmin=-big, nmax=big, n_step=None, n_limit=None))
    assert ids(adaptive) == ids(fixed)


def test_budget_box_hits_n_limit(graphene):
    params = exact(40, max_cell_area=40 * cell_area(graphene), nmin=-2, nmax=2, n_step=1, n_limit=3)
    records = find_candidates(graphene, graphene, params)
    assert records and records[0].search_box == {"nmin": -3, "nmax": 4, "stopped_by": "n_limit"}


def test_strained_search_keeps_the_fixed_box(graphene):
    params = SearchParams(degmin=21.0, degmax=22.5, goodangles=(60.0,), nmin=-6, nmax=6, n_step=2, n_limit=20)
    records = find_candidates(graphene, graphene, params, strain_limits=(0.5, 0.5))
    assert records and records[0].search_box == {"nmin": -6, "nmax": 6, "stopped_by": "fixed (strained)"}


# --- stacks: max_atoms, spec, resume --------------------------------------------------
def test_max_atoms_bounds_every_round_and_resumes(graphene, tmp_path):
    max_atoms = 300
    area = max_atoms / stack_atoms_per_area([graphene] * 3)
    base = exact(area / cell_area(graphene), nmin=-10, nmax=10, n_step=10, n_limit=200,
                 max_matches_per_angle="auto")
    schedule, filters = SearchSchedule(base), Filters(max_residual=1e-3, max_layer_residual=1e-3)
    run_dir = tmp_path / "run"
    result = build_stack([graphene] * 3, schedule, filters, run_dir=run_dir, max_atoms=max_atoms, log=None)
    assert result.final
    assert all(cell_area(r) <= area * (1 + 1e-9) for r in result.final)
    assert all(r.search_box["stopped_by"] == "budget" for r in result.final)
    spec = yaml.safe_load((run_dir / "stack_spec.yaml").read_text())
    assert spec["max_atoms"] == max_atoms and "max_cell_area" not in spec["search"]["default"]
    again = build_stack([graphene] * 3, schedule, filters, run_dir=run_dir, max_atoms=max_atoms, log=None,
                        resume=True)
    assert ids(again.final) == ids(result.final)
    with pytest.raises(ValueError, match="job"):
        build_stack([graphene] * 3, schedule, filters, run_dir=run_dir, max_atoms=400, log=None, resume=True)


def test_unset_new_params_leave_the_saved_spec_unchanged():
    saved = SearchSchedule(SearchParams()).to_dict()["default"]
    assert not {"n_step", "n_limit", "max_cell_area", "twists"} & set(saved)
    used = SearchSchedule(SearchParams(n_step=5, n_limit=50, twists=(21.79,))).to_dict()["default"]
    assert used["n_step"] == 5 and used["twists"] == [21.79] and "max_cell_area" not in used


def test_spec_max_atoms(tmp_path):
    from MLM.spec import parse_stack_spec

    layer = {"poscar": GRAPHENE_POSCAR, "material": "graphene"}
    spec = parse_stack_spec({"name": "g", "layers": [layer, layer], "max_atoms": 200})
    assert spec.max_atoms == 200
    with pytest.raises(ValueError, match="max_atoms"):
        parse_stack_spec({"name": "g", "layers": [layer, layer], "max_atoms": -1})


@pytest.mark.slow
def test_five_layer_graphene_example_is_reproduced(graphene, tmp_path):
    """The shipped example run (made with the prototype script) from the package alone."""
    import pandas as pd

    area = 1000 / stack_atoms_per_area([graphene] * 5)
    base = exact(area / cell_area(graphene), nmin=-10, nmax=10, n_step=10, n_limit=200,
                 max_matches_per_angle="auto")
    build_stack([graphene] * 5, SearchSchedule(base), Filters(max_residual=1e-3, max_layer_residual=1e-3),
                run_dir=tmp_path / "run", max_atoms=1000, workers=4, log=None)
    new = pd.read_csv(tmp_path / "run" / "index.csv")
    reference = pd.read_csv("examples/runs/graphene_5layer/index.csv")
    assert set(new["id"]) == set(reference["id"])  # all 553 records, every level, rejected ones too
    final = new[(new["n_layers"] == 5) & new["passed_filter"]]
    assert len(final) == 382
