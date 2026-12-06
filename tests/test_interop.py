"""MLM structures for ASE, pymatgen and atomate2/jobflow (:mod:`MLM.interop`).

pymatgen and atomate2 are optional; their tests are skipped where they are not installed.
"""

import numpy as np
import pytest

from MLM.build import _build_from_run, default_search_dirs
from MLM.interop import built_structure, flow, provenance, structure

RUN = "examples/runs/graphene_5layer"
STACK = "graphene_5_21.79_21.79_38.21_38.21_a960dd"  # 70 atoms, five layers
GAP = -2.5023  # 3.35 Å between graphene sheets (their atoms sit at z = 5.85 Å in the POSCAR)


@pytest.fixture(scope="module")
def built():
    return _build_from_run(RUN, STACK, GAP, 50.0, default_search_dirs(RUN), None, None)


def test_ase_atoms_carry_layers_and_provenance(built):
    atoms = structure(RUN, STACK, interlayer_gap=GAP)
    assert len(atoms) == 70 and atoms.get_chemical_formula() == "C70"
    assert np.allclose(atoms.positions, built.atoms[["x", "y", "z"]].to_numpy())
    assert np.allclose(atoms.cell, built.cell)
    assert np.bincount(atoms.get_tags()).tolist() == [14] * 5  # 14 atoms in each of the five layers
    assert atoms.info["mlm_id"] == STACK and atoms.info["mlm_n_layers"] == 5
    assert atoms.info["mlm_interface_twists"] == pytest.approx([21.7868, 38.2132, 21.7868, 38.2132], abs=1e-4)


def test_failed_checks_are_refused():
    with pytest.raises(ValueError, match="failed its checks"):
        built_structure(RUN, STACK, interlayer_gap=-5.0)  # layers on top of each other
    assert len(built_structure(RUN, STACK, interlayer_gap=-5.0, check=False).atoms) == 70
    with pytest.raises(ValueError, match="fmt"):
        structure(RUN, STACK, fmt="cif")


def test_pymatgen_structure(built):
    pytest.importorskip("pymatgen")
    pmg = structure(RUN, STACK, fmt="pymatgen", interlayer_gap=GAP)
    assert pmg.composition.reduced_formula == "C" and len(pmg) == 70
    assert np.allclose(pmg.lattice.matrix, built.cell)
    assert np.allclose(pmg.cart_coords, built.atoms[["x", "y", "z"]].to_numpy())
    assert sorted(set(pmg.site_properties["layer"])) == [0, 1, 2, 3, 4]
    assert pmg.properties["mlm_id"] == STACK


def test_flow_runs_one_job_per_structure_with_provenance(tmp_path, monkeypatch):
    jobflow = pytest.importorskip("jobflow")
    pytest.importorskip("pymatgen")
    from dataclasses import dataclass

    @dataclass
    class CountAtoms(jobflow.Maker):  # stands in for any atomate2 Maker (VASP, force field, ...)
        name: str = "count"

        @jobflow.job
        def make(self, structure):
            return {"n_atoms": len(structure), "layers": sorted(set(structure.site_properties["layer"]))}

    second = "graphene_5_27.80_27.80_32.20_32.20_" + _suffix("graphene_5_27.80_27.80_32.20_32.20_")
    workflow = flow(RUN, [STACK, second], CountAtoms(), interlayer_gap=GAP)
    assert [job.metadata["mlm_id"] for job in workflow.jobs] == [STACK, second]
    monkeypatch.chdir(tmp_path)
    responses = jobflow.run_locally(workflow, log=False)
    outputs = [responses[job.uuid][1].output for job in workflow.jobs]
    assert outputs[0] == {"n_atoms": 70, "layers": [0, 1, 2, 3, 4]}
    assert outputs[1]["n_atoms"] == 130


def _suffix(prefix):
    import pandas as pd

    ids = pd.read_csv(f"{RUN}/index.csv")["id"]
    return next(i for i in ids if i.startswith(prefix))[len(prefix):]


def test_provenance_is_plain_data():
    from MLM.index import get

    data = provenance(get(RUN, STACK))
    assert set(data) >= {"mlm_id", "mlm_interface_twists", "mlm_residual"}
    assert all(isinstance(t, float) for t in data["mlm_interface_twists"])
