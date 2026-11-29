"""Flip/mirror pruning (``build_stack(symmetry=...)``, :mod:`MLM.stack_symmetry`).

The pruning must never lose a structure: the exhaustive test walks every twist sequence
over a small twist set through the tournament and checks that the representative of
every class survives every skip, window and block filter; the runs then check that a
reduced run keeps exactly the representatives of the full run.
"""

import itertools
from dataclasses import dataclass

import numpy as np
import pytest
from conftest import GRAPHENE_POSCAR

from MLM.commensurate import hexagonal_twists
from MLM.index import find, load_index
from MLM.search import Filters, SearchParams, SearchSchedule, build_stack, plan_rounds, stack_atoms_per_area
from MLM.stack_symmetry import (
    StackSymmetry,
    class_key,
    class_size,
    images,
    interface_twists,
    is_representative,
)
from MLM.structure import MoireStructure


@dataclass
class Block:  # what the pruning reads of a record: its interface twists
    interface_twists: list


TWISTS = (7.0, 13.0, 21.0, 30.0, 39.0, 47.0, 53.0)  # closed under t -> 60 - t, incl. the self-image 30


def walk(symmetry, twists):
    """Build the stack of ``twists`` (interfaces 1..N-1) through the tournament; False if a
    search would be skipped, its window would miss the twist, or a block would be dropped."""
    n = symmetry.n_layers
    blocks = {(i, i + 1): Block([]) for i in range(n)}
    for steps in plan_rounds(n):
        new = {}
        for step in steps:
            if step.is_carry:
                new[step.result] = blocks[step.lower]
                continue
            lower, upper = blocks[step.lower], blocks[step.upper_span]
            window = symmetry.search_window(step, lower, upper)
            junction = twists[step.interface - 1]
            if window is None or not window[0] <= junction <= window[1]:
                return False
            block = Block(lower.interface_twists + [junction] + upper.interface_twists)
            if not symmetry.keep_block(block, step.result):
                return False
            new[step.result] = block
        blocks = new
    return True


@pytest.mark.parametrize("n_layers", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("mirror", [False, True])
def test_every_class_keeps_exactly_its_representative(n_layers, mirror):
    symmetry = StackSymmetry.for_plan(plan_rounds(n_layers), n_layers, 60.0, mirror)
    classes = {}
    for twists in itertools.product(TWISTS, repeat=n_layers - 1):
        twists = list(twists)
        survives = walk(symmetry, twists)
        assert survives == is_representative(twists, 60.0, mirror, symmetry.key_order)  # pruning is exact here
        classes.setdefault(class_key(twists, 60.0, mirror), []).append((tuple(twists), survives))
    for members in classes.values():
        kept = {twists for twists, survives in members if survives}
        assert len(kept) == 1, members  # one stack per structure, never none
        assert len({twists for twists, _ in members}) == class_size(members[0][0], 60.0, mirror)


def test_key_order_starts_where_flip_partners_are_known_early():
    assert StackSymmetry.for_plan(plan_rounds(5), 5, 60.0, True).key_order == (3, 1, 2, 4)
    assert StackSymmetry.for_plan(plan_rounds(3), 3, 60.0, True).key_order[0] == 1
    for n in range(2, 9):
        order = StackSymmetry.for_plan(plan_rounds(n), n, 60.0, True).key_order
        assert sorted(order) == list(range(1, n))


def test_images_and_classes():
    assert images([10.0, 20.0], 60.0, True) == [[10.0, 20.0], [20.0, 10.0], [50.0, 40.0], [40.0, 50.0]]
    assert class_size([30.0, 30.0], 60.0, True) == 1 and class_size([10.0, 10.0], 60.0, True) == 2


# --- runs ---------------------------------------------------------------------------------
@pytest.fixture
def graphene():
    return MoireStructure.from_poscar(GRAPHENE_POSCAR, "graphene")


def exact_params(graphene, n_layers, max_atoms, **overrides):
    cells = max_atoms / stack_atoms_per_area([graphene] * n_layers) / abs(np.linalg.det(graphene.lattice_vectors))
    params = SearchParams(degmin=0.5, degmax=59.5, goodangles=(60.0,), include_axes=True, dtol=1e-6,
                          n_step=10, n_limit=200, twists=tuple(hexagonal_twists(cells, 0.5, 59.5)))
    return SearchParams(**{**params.__dict__, **overrides})


FILTERS = Filters(max_residual=1e-3, max_layer_residual=1e-3)


def run(graphene, tmp_path, name, n_layers, max_atoms, params, **options):
    run_dir = tmp_path / name
    build_stack([graphene] * n_layers, SearchSchedule(params), FILTERS, run_dir=run_dir, max_atoms=max_atoms,
                log=None, **options)
    return run_dir


def final(run_dir, n_layers):
    from MLM.index import get_many

    return get_many(run_dir, list(find(run_dir, n_layers=n_layers, passed_filter=True)["id"]))


@pytest.mark.parametrize("n_layers, max_atoms, mode, workers", [
    (5, 1000, "flip+mirror", 3), (5, 1000, "flip", 1), (4, 500, "flip+mirror", 1), (3, 400, "flip+mirror", 1),
])
def test_reduced_run_keeps_the_representatives_of_the_full_run(graphene, tmp_path, n_layers, max_atoms, mode,
                                                               workers):
    params = exact_params(graphene, n_layers, max_atoms)
    full = run(graphene, tmp_path, "full", n_layers, max_atoms, params)
    reduced = run(graphene, tmp_path, "reduced", n_layers, max_atoms, params, symmetry=mode, workers=workers)
    mirror = mode == "flip+mirror"
    symmetry = StackSymmetry.for_plan(plan_rounds(n_layers), n_layers, 60.0, mirror)
    full_final, reduced_final = final(full, n_layers), final(reduced, n_layers)
    expected = sorted(r.id for r in full_final if symmetry.keep_block(r, (0, n_layers)))
    assert sorted(r.id for r in reduced_final) == expected
    keys = [class_key(interface_twists(r, 60.0), 60.0, mirror) for r in reduced_final]
    assert len(set(keys)) == len(keys) == len({class_key(interface_twists(r, 60.0), 60.0, mirror) for r in full_final})
    assert sum(class_size(interface_twists(r, 60.0), 60.0, mirror) for r in reduced_final) == len(full_final)
    assert set(load_index(reduced)["id"]) <= set(load_index(full)["id"])  # nothing the full run did not find
    if n_layers == 5:  # classes of 4 stacks (2 with flip only), fewer when a stack is its own image
        assert len(reduced_final) < len(full_final) / (3 if mirror else 1.8)


def test_reduced_grid_run(graphene, tmp_path):
    """On a twist grid (windows widened by a margin, exact filter after)."""
    params = SearchParams(degmin=0.5, degmax=59.5, degstep=0.01, goodangles=(60.0,), include_axes=True,
                          n_step=10, n_limit=100)
    full = run(graphene, tmp_path, "full", 3, 200, params)
    reduced = run(graphene, tmp_path, "reduced", 3, 200, params, symmetry="flip+mirror")
    symmetry = StackSymmetry.for_plan(plan_rounds(3), 3, 60.0, True)
    full_final = final(full, 3)
    expected = sorted(r.id for r in full_final if symmetry.keep_block(r, (0, 3)))
    assert expected and sorted(r.id for r in final(reduced, 3)) == expected


@pytest.mark.parametrize("problem, match", [
    ("different layers", "identical layers"),
    ("strain", "rigid"),
    ("per-interface params", "same search parameters"),
    ("asymmetric window", "symmetric"),
    ("merge", "merge_equivalent_twists"),
    ("mode", "symmetry must be one of"),
])
def test_symmetry_is_refused_where_it_does_not_apply(graphene, tmp_path, problem, match):
    params = exact_params(graphene, 3, 300)
    layers, schedule, options = [graphene] * 3, SearchSchedule(params), {"symmetry": "flip+mirror"}
    if problem == "different layers":
        layers = [graphene, MoireStructure.from_poscar(GRAPHENE_POSCAR, "other"), graphene]
    elif problem == "strain":
        options["strain_limits"] = [0.5, 0.0, 0.0]
    elif problem == "per-interface params":
        schedule = SearchSchedule(params, interfaces={2: {"degmin": 1.0}})
    elif problem == "asymmetric window":
        schedule = SearchSchedule(SearchParams(**{**params.__dict__, "degmax": 30.0}))  # t and 60 - t never both
    elif problem == "merge":
        schedule = SearchSchedule(SearchParams(**{**params.__dict__, "merge_equivalent_twists": "rotation"}))
    else:
        options["symmetry"] = "mirror"
    with pytest.raises(ValueError, match=match):
        build_stack(layers, schedule, FILTERS, run_dir=tmp_path / "x", max_atoms=300, log=None, **options)


def test_symmetry_in_the_spec_and_resume(graphene, tmp_path):
    import yaml

    from MLM.spec import parse_stack_spec

    params = exact_params(graphene, 3, 300)
    run_dir = run(graphene, tmp_path, "r", 3, 300, params, symmetry="flip+mirror")
    saved = yaml.safe_load((run_dir / "stack_spec.yaml").read_text())
    assert saved["symmetry"] == "flip+mirror"
    assert parse_stack_spec({**saved, "layers": saved["layers"]}).symmetry == "flip+mirror"
    with pytest.raises(ValueError, match="job"):  # resuming with another symmetry is a different job
        build_stack([graphene] * 3, SearchSchedule(params), FILTERS, run_dir=run_dir, max_atoms=300, log=None,
                    resume=True)
    plain = run(graphene, tmp_path, "plain", 3, 300, params)
    assert "symmetry" not in yaml.safe_load((plain / "stack_spec.yaml").read_text())
