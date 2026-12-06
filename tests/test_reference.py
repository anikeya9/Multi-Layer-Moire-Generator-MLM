"""docs/REFERENCE.md is generated from the code (dev/make_reference.py) and must be current."""

import importlib.util
from pathlib import Path


def test_reference_is_up_to_date():
    spec = importlib.util.spec_from_file_location("make_reference", "dev/make_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert Path("docs/REFERENCE.md").read_text(encoding="utf-8") == module.render(), \
        "docs/REFERENCE.md is out of date: run python dev/make_reference.py"


def test_reference_lists_every_option():
    from dataclasses import fields

    from MLM.search import Filters, SearchParams

    text = Path("docs/REFERENCE.md").read_text(encoding="utf-8")
    for cls in (SearchParams, Filters):
        assert all(f"| `{field.name}` |" in text for field in fields(cls))
    for command in ("run", "find", "show", "write", "check", "export", "fetch", "eln", "ask", "gui"):
        assert f"### mlm {command}" in text
