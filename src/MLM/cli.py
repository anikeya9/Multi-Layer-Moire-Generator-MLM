"""Command-line interface: ``python -m MLM <command> ...``.

Commands
--------
``run``    run a stack spec              ``python -m MLM run examples/bto_trilayer_demo.yaml``
``find``   query a run's index table     ``python -m MLM find runs/bto_trilayer_demo --n-layers 3``
``show``   print a recipe and lineage    ``python -m MLM show runs/bto_trilayer_demo <id>``
``write``  rebuild atoms, write a file   ``python -m MLM write runs/bto_trilayer_demo <id> --fmt lammps``
``check``  sanity checks of a structure ``python -m MLM check runs/bto_trilayer_demo <id>``
``export`` YAML recipes of a run        ``python -m MLM export runs/big --max-atoms 1000``
``fetch``  a layer from OPTIMADE        ``python -m MLM fetch mc2d --formula MoS2 --out mos2.vasp``
``eln``    export to a lab notebook     ``python -m MLM eln runs/g5 --max-atoms 500 --out g5.eln``
``ask``    ask the help assistant       ``python -m MLM ask "how do I resume a run?"`` (local model, Ollama)
``gui``    graphical interface (Voilà)  ``python -m MLM gui``

Every command is a thin wrapper around the Python API (``MLM.spec``, ``MLM.index``,
``MLM.build``); see ``docs/IMPLEMENTATION_NOTES.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from MLM.build import FORMATS, _build_from_run, check_structure, default_out, default_search_dirs, write_built
from MLM.checks import check_built
from MLM.index import export_recipes, find, get, lineage
from MLM.spec import run_stack_spec

#: Columns printed by ``find`` (the full table is in index.csv).
FIND_COLUMNS = ["id", "n_layers", "n_atoms", "twists", "angle_between_vectors", "residual",
                "cumulative_residual", "max_layer_residual", "max_strain", "cell_area", "passed_filter"]


def _cmd_run(args: argparse.Namespace) -> int:
    result = run_stack_spec(args.spec, base_dir=args.base_dir, dry_run=args.dry_run,
                            log=None if args.quiet else print, workers=args.workers, resume=args.resume,
                            index_format=args.index_format, yaml_files=True if args.yaml_files else None)
    if not args.dry_run:
        print()
        print(result.summary())
    return 0


def _cmd_find(args: argparse.Namespace) -> int:
    material = args.material
    if material is not None and "," in material:
        material = material.split(",")  # exact stacking order, e.g. pto,sto
    passed = {None: None, "yes": True, "no": False}[args.passed]
    table = find(args.run_dir, n_layers=args.n_layers, max_cumulative_residual=args.max_cumulative_residual,
                 angle_between_vectors=args.angle, material=material, passed_filter=passed,
                 max_cell_area=args.max_cell_area, max_strain=args.max_strain, max_atoms=args.max_atoms)
    if args.sort:
        table = table.sort_values(args.sort, ascending=not args.descending, na_position="last", kind="stable")
    with pd.option_context("display.max_rows", args.limit, "display.width", 200, "display.max_columns", 20):
        print(table[FIND_COLUMNS].head(args.limit).to_string(index=False))
    print(f"\n{len(table)} matching structure(s)")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    if args.ids:
        ids = list(args.ids)
    else:
        passed = {None: None, "yes": True, "no": False}[args.passed]
        ids = list(find(args.run_dir, n_layers=args.n_layers, passed_filter=passed, max_atoms=args.max_atoms)["id"])
    paths = export_recipes(args.run_dir, ids, args.out)
    where = args.out if args.out is not None else Path(args.run_dir) / "yamls"
    print(f"wrote {len(paths)} recipe(s) to {where}")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    from MLM import assistant

    question = " ".join(args.question)
    if args.sources_only:
        for section in assistant.retrieve(question, args.k):
            print(f"[{section.name}]")
        return 0
    try:
        answer = assistant.ask(question, model=args.model, host=args.host, k=args.k)
    except RuntimeError as error:
        print(error)
        return 1
    print(answer)
    if args.show_sources:
        print("\nSections given to the model:")
        for section in answer.sources:
            print(f"  [{section.name}]")
    print(f"\n({answer.model}, {answer.seconds:.1f} s; answers come from the MLM documentation — check them)")
    return 0


def _cmd_eln(args: argparse.Namespace) -> int:
    from MLM.eln import export_eln

    if args.ids:
        ids = list(args.ids)
    else:
        table = find(args.run_dir, n_layers=args.n_layers, passed_filter=True, max_atoms=args.max_atoms)
        ids = list(table.sort_values("n_atoms", kind="stable")["id"])[:args.limit]
    if not ids:
        print("no structures match")
        return 1
    path = export_eln(args.run_dir, ids, args.out, interlayer_gap=args.gap, vacuum=args.vacuum, lammps=args.lammps,
                      author=args.author, orcid=args.orcid, affiliation=args.affiliation, license_url=args.license)
    print(f"wrote {len(ids)} structure(s) to {path} (import it in eLabFTW, Chemotion, Kadi4Mat, RSpace, ...)")
    return 0


def _cmd_fetch(args: argparse.Namespace) -> int:
    from MLM import optimade

    if args.id:
        entries = [optimade.get_entry(args.provider, args.id)]
    else:
        entries = optimade.search(args.provider, formula=args.formula, filter=args.filter, limit=args.limit)
    if not entries:
        print("no structures found")
        return 1
    print(optimade.describe(entries))
    if args.list:
        return 0
    if args.out is None:
        print("\ngive --out FILE to write one (--pick N chooses which; default 0)")
        return 0
    if not 0 <= args.pick < len(entries):
        print(f"--pick must be between 0 and {len(entries) - 1}")
        return 1
    path = optimade.write_layer(entries[args.pick], args.out, args.vacuum)
    print(f"\nwrote [{args.pick}] to {path}")
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    record = get(args.run_dir, args.id)
    import yaml

    print(yaml.safe_dump(record.to_dict(), sort_keys=False, default_flow_style=None))
    print("lineage:")
    print(lineage(args.run_dir, args.id).format(indent="  "))
    return 0


def _cmd_write(args: argparse.Namespace) -> int:
    # Build once, check (without the space group: spglib takes minutes on large cells), write.
    search_dirs = default_search_dirs(args.run_dir)
    built = _build_from_run(args.run_dir, args.id, args.gap, args.vacuum, search_dirs, None, None)
    report = check_built(built, search_dirs=search_dirs, symmetry=False)
    out = args.out if args.out is not None else default_out(args.run_dir, args.id, args.fmt)
    path = write_built(built, args.fmt, out)
    print(path)
    print(report)
    return 0


def _cmd_gui(args: argparse.Namespace) -> int:
    from MLM.gui import launch

    return launch(port=args.port, open_browser=not args.no_browser)


def _cmd_check(args: argparse.Namespace) -> int:
    report = check_structure(args.run_dir, args.id, interlayer_gap=args.gap, vacuum=args.vacuum)
    print(report)
    return 0 if report.ok else 1


def build_parser() -> argparse.ArgumentParser:
    """The argparse parser (separate function so tests can inspect it)."""
    parser = argparse.ArgumentParser(prog="python -m MLM", description="Multi-layer moiré search and structure tools.")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run a stack spec (YAML job file)")
    run.add_argument("spec", type=Path, help="stack spec: the YAML job file (see examples/*.yaml)")
    run.add_argument("--base-dir", type=Path, default=None,
                     help="directory relative paths in the spec start from (default: cwd)")
    run.add_argument("--dry-run", action="store_true", help="show the planned work without searching")
    run.add_argument("--quiet", action="store_true", help="no progress messages")
    run.add_argument("--workers", type=int, default=1,
                     help="parallel processes for the searches of a step (0 = all cores)")
    run.add_argument("--resume", action="store_true", help="continue an interrupted run in the same output_dir")
    run.add_argument("--index-format", choices=["csv", "sqlite"], default="csv",
                     help="index file format (sqlite for very large runs: recipes kept in index.sqlite)")
    run.add_argument("--yaml-files", action="store_true",
                     help="with --index-format sqlite: also write one YAML file per candidate")
    run.set_defaults(handler=_cmd_run)

    export = commands.add_parser("export", help="write YAML recipes of a run (all, chosen ids, or a filter)")
    export.add_argument("run_dir", type=Path, help="run directory (made by mlm run / build_stack)")
    export.add_argument("ids", nargs="*", help="structure ids (default: every structure matching the filters)")
    export.add_argument("--n-layers", type=int, help="only structures with this many layers")
    export.add_argument("--max-atoms", type=int, help="only structures with at most this many atoms")
    export.add_argument("--passed", choices=["yes", "no"], help="only structures that passed / failed the filters")
    export.add_argument("--out", type=Path, default=None, help="directory (default: <run_dir>/yamls)")
    export.set_defaults(handler=_cmd_export)

    ask = commands.add_parser("ask", help="ask the help assistant (a local language model, via Ollama)")
    ask.add_argument("question", nargs="+", help="your question, in plain words")
    ask.add_argument("--model", default="qwen2.5:3b", help="Ollama model (default qwen2.5:3b)")
    ask.add_argument("--host", default="http://localhost:11434", help="Ollama server")
    ask.add_argument("--k", type=int, default=5, help="documentation sections given to the model (default 5)")
    ask.add_argument("--show-sources", action="store_true", help="also list the sections given to the model")
    ask.add_argument("--sources-only", action="store_true",
                     help="only list the documentation sections that match (no model needed)")
    ask.set_defaults(handler=_cmd_ask)

    eln = commands.add_parser("eln", help="export structures to an .eln file for electronic lab notebooks")
    eln.add_argument("run_dir", type=Path, help="run directory (made by mlm run / build_stack)")
    eln.add_argument("ids", nargs="*", help="structure ids (default: the smallest that match the filters)")
    eln.add_argument("--out", type=Path, required=True, help="archive to write (.eln)")
    eln.add_argument("--n-layers", type=int, help="only structures with this many layers")
    eln.add_argument("--max-atoms", type=int, help="only structures with at most this many atoms")
    eln.add_argument("--limit", type=int, default=50, help="most structures exported when filtering (default 50)")
    eln.add_argument("--gap", type=float, default=3.0, help="interlayer gap in Å (default 3)")
    eln.add_argument("--vacuum", type=float, default=20.0, help="vacuum along c in Å (default 20)")
    eln.add_argument("--lammps", action="store_true", help="also include LAMMPS data files")
    eln.add_argument("--author", help="author of the entries, e.g. \"A. Researcher\"")
    eln.add_argument("--orcid", help="the author's ORCID, e.g. 0000-0002-1825-0097")
    eln.add_argument("--affiliation", help="the author's organisation")
    eln.add_argument("--license", help="licence URL, e.g. https://creativecommons.org/licenses/by/4.0/")
    eln.set_defaults(handler=_cmd_eln)

    fetch = commands.add_parser("fetch", help="download a layer from an OPTIMADE database (mc2d, 2dmatpedia, ...)")
    fetch.add_argument("provider", help="mc2d, 2dmatpedia, or an OPTIMADE base URL")
    fetch.add_argument("--formula", help="reduced formula, e.g. MoS2, BN, C")
    fetch.add_argument("--filter", help="an OPTIMADE filter, e.g. 'elements HAS ALL \"Mo\",\"S\"'")
    fetch.add_argument("--id", help="one entry by its id (instead of a search)")
    fetch.add_argument("--limit", type=int, default=20, help="most entries listed (default 20)")
    fetch.add_argument("--list", action="store_true", help="only list what matches")
    fetch.add_argument("--pick", type=int, default=0, help="which listed entry to write (default 0)")
    fetch.add_argument("--out", type=Path, default=None, help="POSCAR to write")
    fetch.add_argument("--vacuum", type=float, default=None, help="total vacuum along c in Å (default: as stored)")
    fetch.set_defaults(handler=_cmd_fetch)

    query = commands.add_parser("find", help="filter a run's index.csv")
    query.add_argument("run_dir", type=Path, help="run directory (made by mlm run / build_stack)")
    query.add_argument("--n-layers", type=int, help="only structures with this many layers")
    query.add_argument("--max-cumulative-residual", type=float, help="largest cumulative residual (Å)")
    query.add_argument("--angle", type=float, help="angle between the cell vectors (deg)")
    query.add_argument("--material", help="'bto' = only bto; 'pto,sto' = exact stacking order")
    query.add_argument("--passed", choices=["yes", "no"], help="only candidates that passed / failed the filters")
    query.add_argument("--max-cell-area", type=float, help="largest cell area (Å²)")
    query.add_argument("--max-atoms", type=int, help="atoms in the cell")
    query.add_argument("--sort", choices=["n_atoms", "cell_area", "residual", "cumulative_residual",
                                          "max_layer_residual", "max_strain", "twist", "id"],
                       help="sort by this column (default: cumulative_residual)")
    query.add_argument("--descending", action="store_true", help="with --sort: largest first")
    query.add_argument("--max-strain", type=float, help="largest principal strain of any layer, in percent")
    query.add_argument("--limit", type=int, default=50, help="max rows to print (default 50)")
    query.set_defaults(handler=_cmd_find)

    show = commands.add_parser("show", help="print one recipe and its lineage")
    show.add_argument("run_dir", type=Path, help="run directory (made by mlm run / build_stack)")
    show.add_argument("id", help="structure id (from mlm find)")
    show.set_defaults(handler=_cmd_show)

    write = commands.add_parser("write", help="rebuild atoms of one structure and write VASP/LAMMPS")
    write.add_argument("run_dir", type=Path, help="run directory (made by mlm run / build_stack)")
    write.add_argument("id", help="structure id (from mlm find)")
    write.add_argument("--fmt", choices=sorted(FORMATS), default="vasp", help="file format (default vasp)")
    write.add_argument("--out", type=Path, default=None,
                       help="file to write (default: <run_dir>/structures/<id>.vasp, or .data for LAMMPS)")
    write.add_argument("--gap", type=float, default=3.0, help="interlayer gap in Å (default 3)")
    write.add_argument("--vacuum", type=float, default=50.0, help="vacuum along c in Å (default 50)")
    write.set_defaults(handler=_cmd_write)

    check = commands.add_parser("check", help="rebuild one structure and run the sanity checks")
    check.add_argument("run_dir", type=Path, help="run directory (made by mlm run / build_stack)")
    check.add_argument("id", help="structure id (from mlm find)")
    check.add_argument("--gap", type=float, default=3.0, help="interlayer gap in Å (default 3)")
    check.add_argument("--vacuum", type=float, default=50.0, help="vacuum along c in Å (default 50)")
    check.set_defaults(handler=_cmd_check)

    gui = commands.add_parser("gui", help="open the graphical interface in the browser (Voilà)")
    gui.add_argument("--port", type=int, default=None, help="port of the local web server (default: Voila's, 8866)")
    gui.add_argument("--no-browser", action="store_true", help="only start the server")
    gui.set_defaults(handler=_cmd_gui)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point of ``python -m MLM``; returns the exit code."""
    args = build_parser().parse_args(argv)
    return args.handler(args)
