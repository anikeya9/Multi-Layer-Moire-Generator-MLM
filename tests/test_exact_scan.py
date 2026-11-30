"""Integer-norm search of identical hexagonal / square layers (:mod:`MLM.exact_scan`) and the
square-lattice closed form (:func:`MLM.commensurate.square_twists`).

The integer-norm path replaces the numerical scan only where both are exact, so every
check compares it with the numerical scan: the same match rows, the same records, the
same runs; and it must step aside (or refuse, with ``algebraic=True``) everywhere else.
"""

from dataclasses import replace

import numpy as np
import pytest
from conftest import GRAPHENE_POSCAR

from MLM import fastscan
from MLM.commensurate import hexagonal_twists, square_twists
from MLM.exact_scan import integer_coordinates, root_lattice, scan_points_exact
from MLM.index import load_index
from MLM.search import Filters, SearchParams, SearchSchedule, build_stack, find_candidates, twist_offset
from MLM.structure import MoireStructure, read_primitive

BTO = "moire_structures/bto/bto_1-layer.vasp"
PTO = "moire_structures/PTO_STO/pto_tetra_monolayer.vasp"
STO = "moire_structures/PTO_STO/STO_centered_unit_cell_cubic_monolayer.vasp"
KEYS = ("angle", "n1", "n2", "m1", "m2", "delvec", "norm_m1m2", "matchpoint")

CASES = {  # layer, period, good angle, closed form
    "graphene": (GRAPHENE_POSCAR, 60.0, 60.0, hexagonal_twists),
    "bto": (BTO, 90.0, 90.0, square_twists),
}


def layer(name):
    return MoireStructure.from_poscar(CASES[name][0], name)


def exact_params(name, cells, **overrides):
    _, period, good, closed_form = CASES[name]
    params = SearchParams(degmin=0.5, degmax=period - 0.5, goodangles=(good,), include_axes=True, dtol=1e-6,
                          twists=tuple(closed_form(cells, 0.5, period - 0.5)), max_matches_per_angle=None,
                          nmin=-10, nmax=10)
    return replace(params, **overrides)


# --- the closed form for square lattices -------------------------------------------------
def test_square_twists_equal_a_grid_search():
    bto = layer("bto")
    area = abs(np.linalg.det(bto.lattice_vectors))
    grid = SearchParams(degmin=0.5, degmax=89.5, degstep=0.001, dtol=5e-4, goodangles=(90.0,), include_axes=True,
                        max_matches_per_angle=None, n_step=10, n_limit=100, max_cell_area=100 * area * (1 + 1e-6))
    found = np.array(sorted({r.twist for r in find_candidates(bto, bto, grid)}))
    exact = square_twists(100, 0.5, 89.5)
    assert len(found) == len(exact) > 20
    assert np.abs(found[:, None] - exact[None, :]).min(axis=1).max() <= 0.0011  # each grid twist next to one


# --- building blocks ----------------------------------------------------------------------
def test_root_lattices():
    assert root_lattice(read_primitive(GRAPHENE_POSCAR)["in_plane"]).cross in (1, -1)
    assert root_lattice(read_primitive(BTO)["in_plane"]).cross == 0
    assert root_lattice(np.array([[1.0, 0.0], [0.0, 2.0]])) is None  # rectangular
    assert root_lattice(np.array([[1.0, 0.0], [0.3, 1.0]])) is None  # oblique
    root = root_lattice(np.array([[1.0, 0.0], [0.5, 3 ** 0.5 / 2]]))
    assert root.norms(np.array([[1, 1], [2, -1], [3, 0]])).tolist() == [3, 3, 9]  # Eisenstein norms


def test_integer_coordinates_of_cells():
    graphene = layer("graphene")
    root = root_lattice(read_primitive(GRAPHENE_POSCAR)["in_plane"])
    for record in find_candidates(graphene, graphene, exact_params("graphene", 50)):
        K = integer_coordinates(record.lattice_vectors, root)
        assert K is not None and np.allclose(K @ np.array(root.basis), record.lattice_vectors, atol=1e-8)
        assert abs(round(np.linalg.det(K))) == round(abs(np.linalg.det(record.lattice_vectors)) /
                                                     abs(np.linalg.det(graphene.lattice_vectors)))
    assert integer_coordinates(np.array([[2.5, 0.0], [0.0, 2.5]]), root) is None


@pytest.mark.parametrize("name", ["graphene", "bto"])
@pytest.mark.parametrize("cap", [25, None])
def test_exact_rows_equal_the_numerical_scan(name, cap):
    """Lower: the layer, bilayers, 4-layer blocks; upper: the layer and bilayers."""
    single = layer(name)
    params = exact_params(name, 120)
    twists = np.array(params.twists)
    root = root_lattice(read_primitive(CASES[name][0])["in_plane"])
    bilayers = find_candidates(single, single, params)
    fours = [r for upper in bilayers[:6] for r in find_candidates(bilayers[1], upper, params)][:6]
    assert len(bilayers) > 10 and fours
    n_rows = 0
    for lower in [single] + bilayers[:8] + fours:
        for upper in (single, bilayers[0], bilayers[-1]):
            A, G = lower.lattice_vectors.T, upper.lattice_vectors.T
            angles = twist_offset(lower) + twists
            for points in (fastscan.lattice_points(-12, 13, True), fastscan.shell_points((-9, 9), (-4, 4))):
                numerical = fastscan.scan_points(A, G, angles, 1e-6, points, cap, inverse=True)
                exact = scan_points_exact(A, G, integer_coordinates(lower.lattice_vectors, root),
                                          integer_coordinates(upper.lattice_vectors, root), root, angles, 1e-6,
                                          points, cap)
                assert [[r[k] for k in KEYS] for r in exact] == [[r[k] for k in KEYS] for r in numerical]
                for a, b in zip(exact, numerical):
                    assert a["err_m1"] == pytest.approx(b["err_m1"], abs=1e-12)
                    assert a["m1_true"] == pytest.approx(b["m1_true"], abs=1e-9)
                n_rows += len(numerical)
    assert n_rows > 1000


# --- searches and runs: the same records ------------------------------------------------------
@pytest.mark.parametrize("name", ["graphene", "bto"])
@pytest.mark.parametrize("mode", ["budget", "smallest", "fixed"])
def test_find_candidates_same_with_both_scans(name, mode):
    single = layer(name)
    area = abs(np.linalg.det(single.lattice_vectors))
    options = {"budget": {"n_step": 5, "n_limit": 60, "max_cell_area": 150 * area},
               "smallest": {"n_step": 2, "n_limit": 40, "nmin": -2, "nmax": 2},
               "fixed": {}}[mode]
    params = exact_params(name, 150, max_matches_per_angle="auto", **options)
    bilayers = find_candidates(single, single, params)
    pairs = [(single, single), (bilayers[0], bilayers[3]), (bilayers[2], single), (bilayers[-1], bilayers[1])]
    for lower, upper in pairs:
        auto = find_candidates(lower, upper, params)
        numerical = find_candidates(lower, upper, replace(params, algebraic=False))
        assert [r.id for r in auto] == [r.id for r in numerical]
        assert [r.search_box for r in auto] == [r.search_box for r in numerical]


@pytest.mark.parametrize("name, n_layers, max_atoms", [("bto", 4, 1500), ("graphene", 4, 300)])
def test_whole_run_same_with_both_scans(tmp_path, name, n_layers, max_atoms):
    single = layer(name)
    params = exact_params(name, 1000, n_step=10, n_limit=200, max_matches_per_angle="auto")
    filters = Filters(max_residual=1e-3, max_layer_residual=1e-3)
    for algebraic in (None, False):
        build_stack([single] * n_layers, SearchSchedule(replace(params, algebraic=algebraic)), filters,
                    run_dir=tmp_path / str(algebraic), max_atoms=max_atoms, log=None, workers=2)
    auto, numerical = (load_index(tmp_path / str(a)).drop(columns="path") for a in (None, False))
    assert len(auto) > 10 and auto.equals(numerical)


# --- where it does not apply --------------------------------------------------------------------
def test_other_cases_use_the_numerical_scan_and_algebraic_true_refuses():
    graphene = layer("graphene")
    pto, sto = MoireStructure.from_poscar(PTO, "pto"), MoireStructure.from_poscar(STO, "sto")
    params = exact_params("graphene", 50)
    # strained: the numerical scan (and the same result as asking for it)
    strained = find_candidates(graphene, graphene, replace(params, degstep=0.01, twists=None), strain_limits=(0.2, 0.0))
    assert [r.id for r in strained] == [r.id for r in find_candidates(
        graphene, graphene, replace(params, degstep=0.01, twists=None, algebraic=False), strain_limits=(0.2, 0.0))]
    with pytest.raises(ValueError, match="algebraic=True"):
        find_candidates(pto, sto, replace(exact_params("bto", 50), algebraic=True))  # two different layers
    with pytest.raises(ValueError, match="algebraic=True"):
        find_candidates(graphene, graphene, replace(params, algebraic=True), strain_limits=(0.2, 0.0))
    with pytest.raises(ValueError, match="exact twists"):
        SearchParams(algebraic=True)  # the grid finds near-coincidences, the norms only exact ones
    hetero = exact_params("bto", 30)
    assert [r.id for r in find_candidates(pto, sto, hetero)] == \
        [r.id for r in find_candidates(pto, sto, replace(hetero, algebraic=False))]


# --- exact size prediction in the dry run --------------------------------------------------------
@pytest.mark.parametrize("name, n_layers, max_atoms, symmetry", [
    ("graphene", 5, 1000, "none"), ("graphene", 5, 1000, "flip+mirror"), ("bto", 4, 1500, "flip+mirror"),
    ("graphene", 3, 300, "none"),
])
def test_dry_run_predicts_round_one_exactly(tmp_path, name, n_layers, max_atoms, symmetry):
    single = layer(name)
    params = exact_params(name, 2000, n_step=10, n_limit=200, max_matches_per_angle="auto")
    args = ([single] * n_layers, SearchSchedule(params), Filters(max_residual=1e-3, max_layer_residual=1e-3))
    dry = build_stack(*args, dry_run=True, max_atoms=max_atoms, symmetry=symmetry, log=None)
    real = build_stack(*args, run_dir=tmp_path, max_atoms=max_atoms, symmetry=symmetry, log=None)
    for planned, done in zip(dry.reports, real.reports):
        if planned.round_number == 1 and not planned.step.is_carry:
            assert planned.n_predicted == done.n_found > 0
        if planned.round_number == 2:
            assert planned.n_searches == done.n_searches
    assert "exact, closed form" in dry.summary()


def test_dry_run_does_not_predict_what_it_cannot_know(tmp_path):
    single = layer("graphene")
    grid = SearchParams(degmin=0.5, degmax=59.5, goodangles=(60.0,), n_step=10, n_limit=100)  # a grid: unknown
    dry = build_stack([single] * 3, SearchSchedule(grid), dry_run=True, max_atoms=300, log=None)
    assert all(report.n_predicted is None for report in dry.reports)
