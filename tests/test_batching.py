"""Batched worker tasks, the closed-form inverse in the scanner, and the direct budget box.

All three are speed-ups that must not change any result: the checks compare with the
code paths they replace (serial loop, ``np.linalg.solve``, step-by-step box growth).
"""

import numpy as np
import pytest
from conftest import GRAPHENE_POSCAR

from MLM import fastscan, search
from MLM.commensurate import hexagonal_twists
from MLM.search import Filters, SearchParams, SearchSchedule, build_stack, stack_atoms_per_area
from MLM.structure import MoireStructure


@pytest.fixture
def graphene():
    return MoireStructure.from_poscar(GRAPHENE_POSCAR, "graphene")


# --- closed-form inverse ----------------------------------------------------------------
@pytest.mark.parametrize("scale, relative_tol", [(1.0, 0.0), (1.0003, 0.0), (1.0003, 0.002)])
def test_inverse_gives_the_same_matches_as_solve(scale, relative_tol):
    A = np.array([[2.46, 1.23], [0.0, 2.1304]])
    angles = np.arange(0.5, 59.5, 0.05)
    points = fastscan.lattice_points(-30, 30, True)
    solve = fastscan.scan_points(A, A * scale, angles, 1e-3, points, None, relative_tol)
    inverse = fastscan.scan_points(A, A * scale, angles, 1e-3, points, None, relative_tol, inverse=True)
    assert solve, "the case should have matches"
    keys = ("angle", "n1", "n2", "m1", "m2", "delvec", "norm_m1m2", "matchpoint")
    assert [[r[k] for k in keys] for r in inverse] == [[r[k] for k in keys] for r in solve]
    for r, s in zip(inverse, solve):
        assert r["err_m1"] == pytest.approx(s["err_m1"], abs=1e-12)
        assert r["m2_true"] == pytest.approx(s["m2_true"], abs=1e-12)


# --- filter_rows = match.filtermatches ---------------------------------------------------
@pytest.mark.parametrize("goodangle, scale", [(60.0, 1.0), (90.0, 1.0), (120.0, 1.0003)])
def test_filter_rows_is_filtermatches(goodangle, scale):
    import polars as pl

    from MLM.match import filtermatches

    a1, a2 = np.array([2.46, 0.0]), np.array([1.23, 2.1304])
    A = np.array([a1, a2]).T
    points = fastscan.lattice_points(-25, 25, True)
    rows = fastscan.scan_points(A, A * scale, np.arange(0.5, 59.5, 0.02), 2e-3, points, None)
    reference = filtermatches(a1, a2, pl.DataFrame(rows), goodangle)
    new = fastscan.filter_rows(a1, a2, rows, goodangle)

    def typed(results):  # values and their Python types, in order
        return [[{key: (type(value), value) for key, value in part.items()} for part in item] for item in results]

    assert reference and typed(new) == typed(reference)


# --- budget box -------------------------------------------------------------------------
@pytest.mark.parametrize("power", [1, 2])
def test_smallest_m_beyond_matches_the_step_by_step_loop(power):
    rng = np.random.default_rng(0)
    for coefficient, area in zip(rng.uniform(0.1, 50, 200), rng.uniform(0.0, 1e6, 200)):
        m = 1
        while coefficient * m ** power <= area:
            m += 1
        assert search._smallest_m_beyond(area, coefficient, power) == m
    assert search._smallest_m_beyond(4.0, 1.0, 2) == 3  # exactly on the bound: 2² = 4 is not > 4


# --- task splitting -----------------------------------------------------------------------
@pytest.mark.parametrize("n_lowers, n_uppers, n_workers", [(1, 1, 2), (7, 1, 3), (5, 13, 2), (40, 30, 4), (3, 5000, 2)])
@pytest.mark.parametrize("share", [True, False])
def test_tasks_cover_every_search_once_in_order(n_lowers, n_uppers, n_workers, share):
    lowers, uppers = [f"L{i}" for i in range(n_lowers)], [f"U{j}" for j in range(n_uppers)]
    tasks = search._make_tasks(lowers, uppers, n_workers, share)  # type: ignore[arg-type]
    pairs = []
    for task_lowers, task_uppers, start, stop in tasks:
        assert (task_uppers is None) == share
        ups = uppers[start:stop] if task_uppers is None else task_uppers
        assert len(task_lowers) * len(ups) <= search.MAX_SEARCHES_PER_TASK
        pairs += [(lo, up) for lo in task_lowers for up in ups]
    assert pairs == [(lo, up) for lo in lowers for up in uppers]
    if n_lowers * n_uppers >= n_workers * search.TASKS_PER_WORKER:
        assert len(tasks) >= n_workers * search.TASKS_PER_WORKER // 2  # enough tasks to balance the load


# --- the whole stack: serial = batched, shared or not --------------------------------------
@pytest.mark.parametrize("tweak", [{}, {"MAX_SEARCHES_PER_TASK": 3}, {"SHARED_UPPERS_BYTES": 0}])
def test_parallel_batched_run_equals_serial(graphene, tmp_path, monkeypatch, tweak):
    for name, value in tweak.items():
        monkeypatch.setattr(search, name, value)
    area = 600 / stack_atoms_per_area([graphene] * 4)
    cells = area / abs(np.linalg.det(graphene.lattice_vectors))
    params = SearchParams(degmin=0.5, degmax=59.5, goodangles=(60.0,), include_axes=True, dtol=1e-6,
                          n_step=10, n_limit=200, twists=tuple(hexagonal_twists(cells, 0.5, 59.5)))
    filters = Filters(max_residual=1e-3, max_layer_residual=1e-3)
    runs = {}
    for workers in (1, 3):
        result = build_stack([graphene] * 4, SearchSchedule(params), filters, run_dir=tmp_path / f"w{workers}",
                             max_atoms=600, workers=workers, log=None)
        runs[workers] = [r.id for r in result.final]
        index = (tmp_path / f"w{workers}" / "index.csv").read_text()
        runs[workers, "index"] = index.splitlines()[1:]  # the order every candidate was stored in
    assert runs[1] and runs[1] == runs[3]
    assert runs[1, "index"] == runs[3, "index"]
