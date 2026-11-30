"""Every five-layer twisted graphene stack up to an atom budget.

Usage (from the repository root, in the ``mlm`` environment)::

    python dev/graphene_5layer_deep_search.py --quick            # 1000 atoms, ~10 s
    nohup python dev/graphene_5layer_deep_search.py --max-atoms 80000 > deep.log 2>&1 &
    python dev/graphene_5layer_deep_search.py --resume           # continue after an interruption
    python dev/graphene_5layer_deep_search.py --report-only      # redo the summary / files

What it does
------------
The normal tournament (``build_stack``: (1,2) (3,4) -> (12)(34) -> (1234)+5), where every
interface may take *any* twist in 0.5-59.5° (graphene repeats every 60°; 0 and 60 are the
aligned layer). All of it is package functionality:

- ``max_atoms`` bounds the final 5-layer cell. The final cell is a supercell of every block
  below it, so the same bound (as a cell area) holds in every round;
- ``n_step`` / ``n_limit``: each search sizes its n range to the budget, so every cell within
  the budget is found (``search_box`` in each record says how far it went and why it stopped);
- ``twists``: every interface joins two graphene layers, so its twist is one of the exact
  bilayer commensurate twists (:func:`MLM.commensurate.hexagonal_twists`). Only those are
  tested instead of a fine grid: the same structures, ~65x less CPU, residuals ~1e-10 Å.
  ``--grid`` scans the 0.001° grid instead (for comparison);
- ``symmetry="flip+mirror"`` (default; ``--symmetry none`` for every stack): a stack turned
  upside down or mirrored (t -> 60° − t) is the same structure, so only one stack of each
  such class is searched and kept (:mod:`MLM.stack_symmetry`, ~4x less work). The report
  still counts every stack: each class stands for 1, 2 or 4 of them.

Output (``--run-dir``, default ``runs/graphene_5layer_deep``): the usual run directory
(index, yamls/, stack_spec.yaml, run_info.yaml), plus
``summary_5layer.csv`` every 5-layer stack found: atoms, interface twists (bottom to top),
                       residuals, a key that is the same for stacks related by flipping or
                       mirroring, how many stacks its class has, and whether its files were
                       written and checked
``structures/``        VASP files of the ``--write-top`` smallest distinct stacks, each
                       checked (PBC seam, overlaps, gaps) before writing
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from MLM.commensurate import hexagonal_twists
from MLM.search import Filters, SearchParams, SearchSchedule, build_stack, stack_atoms_per_area
from MLM.stack_symmetry import SYMMETRY_MODES, class_key, class_size
from MLM.stack_symmetry import interface_twists as stack_interface_twists
from MLM.structure import MoireStructure, read_primitive

REPO = Path(__file__).resolve().parents[1]
POSCAR = "moire_structures/graphene/graphene_monolayer.vasp"
N_LAYERS = 5
PERIOD = 60.0  # graphene: twists repeat every 60°
GAP_TARGET = 3.35  # Å between graphene sheets (graphite)


def equivalence_key(record: MoireStructure, digits: int = 9) -> str:
    """Same for stacks related by flipping upside down (reversed order) or a mirror (t -> 60° − t).

    Exact twists: compared to 9 decimals. On a twist grid a stack and its mirror image are
    found at twists that are mirror images only to about the grid step (each search picks
    its own best grid point), so there the key uses 2 decimals: approximate classes.
    """
    twists = stack_interface_twists(record, PERIOD)
    return " ".join(f"{t:.{digits}f}" for t in class_key(twists, PERIOD, True, digits))


def write_checked(run_dir: Path, structure_id: str, out: Path) -> dict[str, Any]:
    """Rebuild one stack at a 3.35 Å gap, run the checks (PBC seam, overlaps, gaps), write VASP."""
    from MLM.build import _build_from_run, default_search_dirs, write_built
    from MLM.checks import check_built

    gap = GAP_TARGET - read_primitive(str(REPO / POSCAR))["coords"][:, 2].min()
    search_dirs = default_search_dirs(run_dir)
    built = _build_from_run(run_dir, structure_id, gap, 50.0, search_dirs, None, None)
    checked = check_built(built, search_dirs=search_dirs, symmetry=False)
    path = write_built(built, "vasp", out)
    if not checked.ok:
        print(f"CHECK FAILED {structure_id}: {checked.problems}")
    return {"written": str(path.relative_to(run_dir)), "check_ok": checked.ok,
            "seam_max_error": checked.info.get("seam_max_error"),
            "min_interlayer": checked.info.get("min_interlayer_distance")}


def write_below(run_dir: Path, limit: int) -> None:
    """Write every stack (equivalent ones included) with fewer than ``limit`` atoms, from summary_5layer.csv."""
    table = pd.read_csv(run_dir / "summary_5layer.csv", low_memory=False)
    chosen = table[table["atoms"] < limit].drop(columns=["written", "check_ok", "seam_max_error", "min_interlayer"])
    folder = run_dir / f"structures_lt{limit}"
    results = []
    for number, structure_id in enumerate(chosen["id"], start=1):
        results.append(write_checked(run_dir, structure_id, folder / f"{structure_id}.vasp"))
        if number % 50 == 0:
            print(f"  {number}/{len(chosen)}", flush=True)
    chosen = pd.concat([chosen.reset_index(drop=True), pd.DataFrame(results)], axis=1)
    chosen.to_csv(folder / "index.csv", index=False)
    print(f"{len(chosen)} stacks < {limit} atoms ({chosen['first_of_its_class'].sum()} distinct up to flip/mirror) "
          f"written to {folder}; checks passed: {chosen['check_ok'].sum()}/{len(chosen)}, "
          f"max seam error {chosen['seam_max_error'].max():.1e} Å")


def report(run_dir: Path, final: Sequence[MoireStructure], density: float, write_top: int,
           every_stack: bool = False, grid: bool = False) -> None:
    """``every_stack``: the run searched every stack (``--symmetry none``), so the number of
    stacks is the number found; otherwise each class found stands for its class size."""
    rows = []
    stops: Counter = Counter()
    for record in final:  # one pass: with SQLite, final is read from disk as it is used
        stops[(record.search_box or {}).get("stopped_by", "fixed")] += 1
        twists = stack_interface_twists(record, PERIOD)
        area = abs(np.linalg.det(record.lattice_vectors))
        rows.append({"id": record.id, "atoms": int(round(density * area)),
                     "atoms_per_layer": int(round(density * area / N_LAYERS)),
                     "cell_length": float(np.linalg.norm(record.lattice_vectors, axis=1).max()),
                     "twists": " ".join(f"{t:.3f}" for t in twists),
                     "distinct_twists": len(set(round(t, 2) for t in twists)),
                     "equivalence_key": equivalence_key(record, 2 if grid else 9),
                     "class_size": class_size(twists, PERIOD, True),
                     "max_layer_residual": record.worst_layer_residual,
                     "cumulative_residual": record.cumulative_residual})
    table = pd.DataFrame(rows)
    if table.empty:
        print("no 5-layer structures found")
        return
    table = table.sort_values(["atoms", "distinct_twists", "max_layer_residual"], ascending=[True, False, True])
    table["first_of_its_class"] = ~table["equivalence_key"].duplicated()

    table["written"], table["check_ok"], table["seam_max_error"], table["min_interlayer"] = "", None, np.nan, np.nan
    for index in table.index[table["first_of_its_class"]][:write_top]:
        structure_id = table.at[index, "id"]
        for key, value in write_checked(run_dir, structure_id, run_dir / "structures" / f"{structure_id}.vasp").items():
            table.at[index, key] = value
    table.to_csv(run_dir / "summary_5layer.csv", index=False)

    classes = table[table["first_of_its_class"]]
    n_stacks = len(table) if every_stack else int(classes["class_size"].sum())
    print(f"\n5-layer stacks: {n_stacks} ({len(classes)} distinct up to flip/mirror"
          f"{', approximate on a twist grid' if grid else ''}), "
          f"{classes['distinct_twists'].eq(4).sum()} distinct classes with four different twists"
          + (" (every stack searched)" if every_stack else " (one stack per class searched)"))
    print(f"atoms: {table['atoms'].min()} .. {table['atoms'].max()}")
    print(f"last search of each stack stopped by: {dict(stops)}")
    if stops.get("n_limit"):
        print("WARNING: some searches hit --n-limit before covering the budget; raise it for a complete result")
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_colwidth", 40):
        print(classes[["atoms", "twists", "max_layer_residual", "check_ok", "seam_max_error", "written"]]
              .head(min(write_top, 40)).to_string(index=False))
    print(f"\nfull table: {run_dir / 'summary_5layer.csv'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", type=Path, default=REPO / "runs" / "graphene_5layer_deep")
    parser.add_argument("--max-atoms", type=int, default=3000, help="largest final 5-layer cell kept")
    parser.add_argument("--degstep", type=float, default=0.001, help="grid step with --grid (also sets the "
                                                                     "angle clustering, 1.5 x step)")
    parser.add_argument("--degmin", type=float, default=0.5)
    parser.add_argument("--degmax", type=float, default=59.5)
    parser.add_argument("--n-step", type=int, default=10)
    parser.add_argument("--n-limit", type=int, default=400, help="never scan beyond |n| <= this")
    parser.add_argument("--max-residual", type=float, default=1e-3, help="Å, for residual and every layer residual")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--write-top", type=int, default=50, help="write + check this many smallest distinct stacks")
    parser.add_argument("--grid", action="store_true",
                        help="scan the whole twist grid in every search (default: only the exact commensurate "
                             "graphene twists, found in closed form; same structures, much faster, ~0 residual)")
    parser.add_argument("--index-format", choices=["csv", "sqlite"], default="sqlite",
                        help="csv for small runs that are kept in git (examples/runs/graphene_5layer)")
    parser.add_argument("--scan", choices=["auto", "numerical", "plain"], default="auto",
                        help="auto: exact integer-norm search (MLM.exact_scan), or on a --grid a coarse pass + "
                             "refinement; numerical: no integer norms; plain: neither (every twist of the grid)")
    parser.add_argument("--symmetry", choices=SYMMETRY_MODES, default="flip+mirror",
                        help="search one stack per flipped/mirrored class (default) or every stack (none)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--report-only", action="store_true", help="only redo summary_5layer.csv and the files")
    parser.add_argument("--write-below", type=int, default=None, metavar="ATOMS",
                        help="only write (and check) every finished stack with fewer atoms, from summary_5layer.csv")
    parser.add_argument("--quick", action="store_true", help="smoke test: 1000-atom budget, own run dir")
    args = parser.parse_args()
    if args.quick:
        args.max_atoms = 1000
        args.run_dir = args.run_dir.with_name(args.run_dir.name + "_quick")
    if args.max_atoms <= 0:
        sys.exit("--max-atoms must be > 0")
    os.chdir(REPO)  # the run stores POSCAR paths relative to the repository
    run_dir = args.run_dir
    if args.write_below is not None:
        write_below(run_dir, args.write_below)
        return 0
    root = MoireStructure.from_poscar(POSCAR, "graphene")
    density = stack_atoms_per_area([root] * N_LAYERS)
    if args.report_only:
        from MLM.index import RecordList, find

        ids = find(run_dir, n_layers=N_LAYERS, passed_filter=True)["id"]
        report(run_dir, RecordList(run_dir, list(ids)), density, args.write_top, args.symmetry == "none", args.grid)
        return 0

    max_cells = args.max_atoms / density / abs(np.linalg.det(root.lattice_vectors))  # per layer
    twists = None if args.grid else tuple(hexagonal_twists(max_cells, args.degmin, args.degmax))
    # At exact twists true matches are exact (~1e-10); a tight dtol drops chance near-coincidences, which
    # could otherwise pose as a smaller cell at the same twist and hide the real one in the de-duplication.
    base = SearchParams(degmin=args.degmin, degmax=args.degmax, degstep=args.degstep, goodangles=(60.0,),
                        include_axes=True, dtol=5e-4 if args.grid else 1e-6,
                        n_step=args.n_step, n_limit=args.n_limit, twists=twists,
                        algebraic=None if args.scan == "auto" else False,
                        refine=False if args.scan == "plain" else None)
    filters = Filters(max_residual=args.max_residual, max_layer_residual=args.max_residual)
    twist_text = "0.001° grid" if args.grid else f"{len(twists or ())} exact bilayer twists"
    print(f"5-layer graphene, {args.degmin}-{args.degmax}°, {twist_text}, budget {args.max_atoms} atoms, "
          f"n_limit {args.n_limit}, symmetry {args.symmetry}, scan {args.scan}, {args.workers} workers", flush=True)

    last = {"t": 0.0}

    def progress(info: dict) -> None:
        now = time.time()
        if info["done"] == info["total"] or now - last["t"] > 60:
            last["t"] = now
            print(f"  {time.strftime('%H:%M:%S')} round {info['round']} {info['step']}: "
                  f"{info['done']}/{info['total']} searches", flush=True)

    started = time.time()
    result = build_stack([root] * N_LAYERS, SearchSchedule(base), filters, run_dir=run_dir, workers=args.workers,
                         resume=args.resume, index_format=args.index_format, progress_callback=progress,
                         max_atoms=args.max_atoms, symmetry=args.symmetry,
                         log=lambda message: print(message, flush=True))
    print(result.summary())
    print(f"search time: {(time.time() - started) / 3600:.2f} h", flush=True)
    if result.status == "finished":
        report(run_dir, result.final, density, args.write_top, args.symmetry == "none", args.grid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
