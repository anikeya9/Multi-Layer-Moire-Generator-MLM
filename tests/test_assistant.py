"""The help assistant (:mod:`MLM.assistant`) without a language model: documentation
sections, retrieval quality on the evaluation questions, command checking, and ``ask`` /
``mlm ask`` with the model replaced by a stub."""

import yaml

from MLM import assistant
from MLM.cli import main

EVAL = yaml.safe_load(open("tests/data/assistant_eval.yaml"))


def matches(section, item):
    return any(source.lower() in section.name.lower() for source in item["sources"])


def test_sections_cover_the_documents_and_the_command_help():
    sections = assistant.load_sections()
    sources = {section.source for section in sections}
    assert set(assistant.DOCUMENTS) <= sources and "mlm --help" in sources
    names = [section.name for section in sections]
    assert any(name.endswith("mlm fetch") for name in names) and any("C3. Layers from OPTIMADE" in n for n in names)
    assert max(len(section.text.split()) for section in sections) < 1000
    assert all("```" not in section.title for section in sections)


def test_the_documentation_holds_every_evaluation_answer():
    """Every question can be answered: its facts are in one of its expected sections."""
    sections = assistant.load_sections()
    for item in EVAL:
        text = " ".join(s.name + " " + s.text for s in sections if matches(s, item)).lower()
        assert text, item["q"]
        assert all(fact.lower() in text for fact in item["facts"]), item["q"]


def test_retrieval_finds_the_right_sections():
    assert len(EVAL) == 50
    found = {k: sum(any(matches(s, item) for s in assistant.retrieve(item["q"], k)) for item in EVAL) for k in (3, 5)}
    assert found[5] >= 45 and found[3] >= 40, found  # measured: 43 / 47 of 50


def test_commands_are_checked_against_the_real_parser():
    assert assistant.check_command("mlm fetch mc2d --formula MoS2 --out mos2.vasp") is None
    assert assistant.check_command("python -m MLM write runs/x ID --fmt lammps --gap 3.35") is None
    assert assistant.check_command("mlm export RUN_DIR [ID ...] [--n-layers N]") is None  # usage style
    assert "unrecognized" in assistant.check_command("mlm fetch mc2d --material MoS2")
    assert "invalid choice" in assistant.check_command("mlm frobnicate x")
    text = "Use `mlm find runs/x --n-layers 3`, or\n    mlm show runs/x ID   # the recipe\nnot `ls -l`."
    assert assistant.commands_in(text) == ["mlm find runs/x --n-layers 3", "mlm show runs/x ID"]


def test_ask_with_a_stub_model(monkeypatch, capsys):
    seen = {}

    def fake_chat(messages, model, host, timeout, options):
        seen["messages"] = messages
        return ("Run `mlm run spec.yaml --resume`. Or `mlm run spec.yaml --restart` (made up).\n"
                "Sources: [TUTORIAL.md > B2. Bigger runs]")

    monkeypatch.setattr(assistant, "_chat", fake_chat)
    answer = assistant.ask("How do I continue an interrupted run?", model="stub")
    assert any("--resume" in s.text for s in answer.sources)  # a section that answers it was retrieved...
    assert all(s.name in seen["messages"][1]["content"] for s in answer.sources)  # ...and given to the model
    assert "ONLY" in seen["messages"][0]["content"]
    assert [command for command, _ in answer.invalid_commands] == ["mlm run spec.yaml --restart"]
    assert "Not a valid MLM command" in str(answer)
    assert main(["ask", "--model", "stub", "--show-sources", "How", "do", "I", "resume?"]) == 0
    assert "Sections given to the model" in capsys.readouterr().out


def test_ask_without_a_server_says_how_to_start_one(monkeypatch, capsys):
    monkeypatch.setattr(assistant, "DEFAULT_HOST", "http://localhost:9")
    assert main(["ask", "--host", "http://localhost:9", "anything"]) == 1
    assert "ollama serve" in capsys.readouterr().out
