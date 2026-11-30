"""Coarse grid + refinement (``SearchParams.refine``, :func:`MLM.fastscan.scan_points_refined`).

The refinement must give exactly the rows of scanning every angle of the grid (it only
skips angles where provably nothing matches), so every check compares the two: raw rows
on many lattices, tolerances, boxes and grids; records of searches in every mode; runs.
"""

from dataclasses import replace

import numpy as np
import pytest
from conftest import GRAPHENE_POSCAR

from MLM import fastscan
from MLM.index import load_index
from MLM.search import SearchParams, SearchSchedule, build_stack, find_candidates
from MLM.spec import load_stack_spec
from MLM.structure import MoireStructure, read_primitive

PTO = "moire_structures/PTO_STO/pto_tetra_monolayer.vasp"
STO = "moire_structures/PTO_STO/STO_centered_unit_cell_cubic_monolayer.vasp"
BTO = "moire_structures/bto/bto_1-layer.vasp"


def basis(path):
    return np.array(read_primitive(path)["in_plane"]).T  # columns


RNG = np.random.default_rng(7)
LATTICES = {
    "graphene": basis(GRAPHENE_POSCAR), "bto": basis(BTO), "pto": basis(PTO), "sto": basis(STO),
    "oblique": np.array([[3.1, 0.7], [0.0, 2.6]]), "oblique2": np.array([[2.4, -1.1], [0.0, 3.3]]),
}
PAIRS = [("graphene", "graphene"), ("bto", "bto"), ("pto", "sto"), ("oblique", "oblique"), ("oblique", "oblique2"),
         ("graphene", "bto")]


def same_rows(a, b):
    return len(a) == len(b) and all(x.keys() == y.keys() and all(np.array_equal(x[k], y[k]) for k in x)
                                    for x, y in zip(a, b))


@pytest.mark.parametrize("lower, upper", PAIRS)
@pytest.mark.parametrize("step, span", [(0.001, 3.0), (0.01, 30.0)])
@pytest.mark.parametrize("tol, relative", [(5e-4, 0.0), (2e-3, 0.0), (5e-4, 0.002)])
def test_refined_rows_equal_every_angle(lower, upper, step, span, tol, relative):
    A, G = LATTICES[lower], LATTICES[upper]
    start = float(RNG.uniform(0.0, 40.0))
    angles = np.arange(start, start + span, step)
    boxes = [fastscan.lattice_points(-12, 13, True), fastscan.shell_points((-18, 18), (-6, 6))]
    if relative:  # strain-like tolerances match many points: smaller boxes
        boxes = [fastscan.lattice_points(-7, 8, True), fastscan.shell_points((-9, 9), (-4, 4))]
    for points in boxes + [fastscan.lattice_points(-4, 5)]:
        for cap in (25, None):
            every_angle = fastscan.scan_points(A, G, angles, tol, points, cap, relative, inverse=True)
            refined = fastscan.scan_points_refined(A, G, angles, step, tol, points, cap, relative)
            assert same_rows(refined, every_angle)


def test_refined_angles_contain_every_angle_with_a_match():
    A = G = LATTICES["graphene"]
    angles = np.arange(5.0, 35.0, 0.002)
    points = fastscan.lattice_points(-20, 21, True)
    every = fastscan.coarse_spacing(A, G, 0.002, points, 1e-3)
    assert every >= 3
    kept = set(fastscan.refined_angles(A, G, angles, every, 1e-3, points).tolist())
    matched = {row["angle"] for row in fastscan.scan_points(A, G, angles, 1e-3, points, None, inverse=True)}
    assert matched and matched <= kept and len(kept) < len(angles) / 5  # far fewer angles, none missed


def test_no_refinement_where_the_widened_tolerance_would_be_too_large():
    A = G = LATTICES["bto"]
    points = fastscan.lattice_points(-400, 401)
    assert fastscan.coarse_spacing(A, G, 0.5, points, 5e-4) == 1  # a coarse grid of a huge box: plain scan


# --- searches and runs ----------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["fixed", "budget", "smallest", "strained"])
def test_find_candidates_same_with_and_without_refinement(mode):
    graphene = MoireStructure.from_poscar(GRAPHENE_POSCAR, "graphene")
    pto, sto = MoireStructure.from_poscar(PTO, "pto"), MoireStructure.from_poscar(STO, "sto")
    area = abs(np.linalg.det(graphene.lattice_vectors))
    base = SearchParams(degmin=0.5, degmax=59.5, degstep=0.005, goodangles=(60.0,), include_axes=True,
                        nmin=-15, nmax=15)
    if mode == "strained":
        pairs, params, strain = [(pto, sto)], replace(base, degmin=-1.0, degmax=25.0, degstep=0.01,
                                                      goodangles=(90.0,), nmin=-10, nmax=10), (0.0, 1.0)
    else:
        options = {"fixed": {}, "budget": {"n_step": 5, "n_limit": 60, "max_cell_area": 120 * area},
                   "smallest": {"n_step": 3, "n_limit": 30, "nmin": -3, "nmax": 3}}[mode]
        pairs, params, strain = [(graphene, graphene)], replace(base, **options), (0.0, 0.0)
    bilayers = find_candidates(*pairs[0], params, strain_limits=strain)
    assert bilayers
    if mode != "strained":
        pairs += [(bilayers[0], graphene), (bilayers[-1], bilayers[0])]
    for lower, upper in pairs:
        limits = strain if lower.is_root and upper.is_root else (0.0, 0.0)
        refined = find_candidates(lower, upper, params, strain_limits=limits)
        every_angle = find_candidates(lower, upper, replace(params, refine=False), strain_limits=limits)
        assert [r.id for r in refined] == [r.id for r in every_angle]


@pytest.mark.parametrize("spec", ["examples/pto_sto_strained_demo.yaml", "examples/bto_trilayer_demo.yaml"])
def test_shipped_specs_same_with_and_without_refinement(tmp_path, spec):
    job = load_stack_spec(spec)
    tables = []
    for refine in (None, False):
        schedule = SearchSchedule(replace(job.schedule.default, refine=refine), job.schedule.rounds,
                                  job.schedule.interfaces)
        build_stack(job.roots("."), schedule, job.filters, run_dir=tmp_path / str(refine), log=None,
                    strain_limits=[layer.strain for layer in job.layers])
        tables.append(load_index(tmp_path / str(refine)).drop(columns="path"))
    assert len(tables[0]) > 3 and tables[0].equals(tables[1])


def test_refine_only_none_or_false():
    with pytest.raises(ValueError, match="refine"):
        SearchParams(refine=True)
