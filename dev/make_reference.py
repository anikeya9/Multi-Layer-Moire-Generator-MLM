"""Write docs/REFERENCE.md: every option of MLM, generated from the code itself.

Usage (from the repository root)::

    python dev/make_reference.py          # rewrite docs/REFERENCE.md
    python dev/make_reference.py --check  # exit 1 if it is out of date (also a test)

The command-line help, the stack-spec format and the docstrings are the single source; this
script only collects them, so the reference cannot drift from the code.
"""

from __future__ import annotations

import argparse
import inspect
import sys
from dataclasses import MISSING, fields
from pathlib import Path

OUT = Path("docs/REFERENCE.md")

#: The Python API in the reference: (module, names), in this order.
API = [
    ("MLM.structure", ["MoireStructure"]),
    ("MLM.search", ["SearchSchedule", "build_stack", "find_candidates", "stack_atoms_per_area"]),
    ("MLM.spec", ["load_stack_spec", "run_stack_spec"]),
    ("MLM.index", ["load_index", "find", "get", "get_many", "lineage", "export_recipes", "rebuild_index"]),
    ("MLM.build", ["write_structure", "check_structure", "build_atoms"]),
    ("MLM.commensurate", ["hexagonal_twists", "square_twists", "twist_cells"]),
    ("MLM.optimade", ["search", "get_entry", "write_layer"]),
    ("MLM.interop", ["structure", "flow"]),
    ("MLM.eln", ["export_eln"]),
    ("MLM.assistant", ["ask", "retrieve"]),
]


def _default(field) -> str:
    if field.default is not MISSING:
        return repr(field.default)
    if field.default_factory is not MISSING:  # type: ignore[misc]
        return repr(field.default_factory())  # type: ignore[misc]
    return "(required)"


def _options_table(cls) -> list[str]:
    lines = ["| option | default |", "|---|---|"]
    lines += [f"| `{field.name}` | `{_default(field)}` |" for field in fields(cls)]
    return lines


def _argument_rows(parser: argparse.ArgumentParser) -> list[str]:
    """One table row per argument: name (and choices), meaning, default."""
    rows = ["| argument | meaning | default |", "|---|---|---|"]
    for action in parser._actions:
        if isinstance(action, (argparse._HelpAction, argparse._SubParsersAction)):
            continue
        name = ", ".join(action.option_strings) if action.option_strings else action.dest
        if action.choices and not isinstance(action, argparse._StoreConstAction):
            name += " {" + ",".join(map(str, action.choices)) + "}"
        if action.nargs in ("+", "*"):
            name += " ..."
        default = "" if action.default in (None, False, argparse.SUPPRESS) or not action.option_strings \
            else f"`{action.default}`"
        meaning = (action.help or "").replace("|", "\\|")
        rows.append(f"| `{name}` | {meaning} | {default} |")
    return rows


def _command_line() -> list[str]:
    from MLM.cli import build_parser

    parser = build_parser()
    lines = ["## 1. Command line", "", "`mlm COMMAND ...` (or `python -m MLM COMMAND ...`); "
             "`mlm COMMAND --help` prints the same.", "", "| command | what it does |", "|---|---|"]
    commands = {}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            helps = {choice.dest: choice.help for choice in action._choices_actions}
            for name, sub in action.choices.items():
                commands[name] = sub
                lines.append(f"| `mlm {name}` | {helps.get(name, '')} |")
    lines.append("")
    for name, sub in commands.items():
        lines += [f"### mlm {name}", "", *_argument_rows(sub), ""]
    return lines


def _stack_spec() -> list[str]:
    import MLM.spec as spec

    doc = inspect.getdoc(spec) or ""
    lines = ["## 2. Stack spec (YAML job file)", "", doc.split("Example\n-------")[0].rstrip(), ""]
    lines += ["Keys: top level " + ", ".join(f"`{k}`" for k in sorted(spec.TOP_LEVEL_KEYS))
              + "; each layer " + ", ".join(f"`{k}`" for k in sorted(spec.LAYER_KEYS))
              + "; `search` " + ", ".join(f"`{k}`" for k in sorted(spec.SEARCH_KEYS))
              + ". `search.default`, `rounds` and `interfaces` take the options of `SearchParams` (§3), "
              "`filters` those of `Filters` (§4).", ""]
    return lines


def _class_section(number: str, title: str, cls) -> list[str]:
    return [f"## {number}. {title}", "", f"`{cls.__module__}.{cls.__name__}`", "",
            *_options_table(cls), "", inspect.getdoc(cls) or "", ""]


def _api() -> list[str]:
    import importlib

    lines = ["## 5. Python functions", ""]
    for module_name, names in API:
        module = importlib.import_module(module_name)
        lines += [f"### `{module_name}`", ""]
        for name in names:
            obj = getattr(module, name)
            if inspect.isclass(obj):
                head = f"class {name}"
            else:
                head = f"{name}{inspect.signature(obj)}"
            lines += [f"#### `{head}`", "", inspect.getdoc(obj) or "", ""]
    return lines


def render() -> str:
    from MLM import search

    lines = ["# MLM reference", "",
             "Every command, option and main function of MLM, generated from the code by "
             "`dev/make_reference.py` (do not edit by hand; `tests/test_reference.py` checks it is current). "
             "For explanations and worked examples see [TUTORIAL.md](TUTORIAL.md).", "",
             "Contents: 1. Command line · 2. Stack spec · 3. Search options (`SearchParams`) · "
             "4. Filters · 5. Python functions", ""]
    lines += _command_line()
    lines += _stack_spec()
    lines += _class_section("3", "Search options: `SearchParams`", search.SearchParams)
    lines += _class_section("4", "Filters: `Filters`", search.Filters)
    lines += _api()
    return "\n".join(line.rstrip() for line in lines).rstrip() + "\n"


def main() -> int:
    text = render()
    if "--check" in sys.argv:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
            print(f"{OUT} is out of date: run python dev/make_reference.py")
            return 1
        print(f"{OUT} is up to date")
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
