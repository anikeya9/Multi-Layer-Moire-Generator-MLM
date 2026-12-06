"""A local help assistant: answers questions about MLM from MLM's own documentation.

``mlm ask "how do I export structures for LAMMPS?"`` finds the sections of the README, the
tutorial, the design notes, the implementation notes and the command-line help that match
the question (BM25, a classic keyword ranking; no extra dependency), and lets a small
language model running on your own computer (through `Ollama <https://ollama.com>`_) answer
from those sections only, citing them. Every ``mlm ...`` command in the answer is checked
against MLM's real command-line parser, and flagged if it is not valid.

Nothing leaves the computer: the model runs locally (``ollama serve``; a 1–4 billion parameter
model in 4-bit form needs 1–3 GB of memory and runs on a CPU, faster with a GPU).

>>> answer = ask("How do I limit the number of atoms?")        # doctest: +SKIP
>>> print(answer)                                               # doctest: +SKIP
"""

from __future__ import annotations

import json
import math
import re
import shlex
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence

#: The documents the assistant knows, relative to the repository root.
DOCUMENTS = ("README.md", "docs/TUTORIAL.md", "docs/REFERENCE.md", "docs/DESIGN.md", "docs/IMPLEMENTATION_NOTES.md")
DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_HOST = "http://localhost:11434"
#: Ranking weight of each source: the user-facing documents first (questions are mostly "how do
#: I ..."), the implementation notes (how and why it was built) last.
SOURCE_WEIGHT = {"mlm --help": 1.4, "docs/TUTORIAL.md": 1.3, "README.md": 1.2, "docs/REFERENCE.md": 1.0,
                 "docs/DESIGN.md": 0.9,
                 "docs/IMPLEMENTATION_NOTES.md": 0.75}

#: Longest section (words) given to the model as one piece; longer ones are split by paragraphs.
MAX_WORDS = 350

SYSTEM_PROMPT = """You are the help assistant of MLM (Multi-Layer Moire), a Python package and command-line \
tool that builds commensurate supercells of twisted multilayer 2D materials.
Answer the user's question using ONLY the documentation sections given below.
- Be short and practical: a few sentences, then a command or a code example if one is in the sections.
- Copy commands and option names exactly as they appear in the sections; never invent options.
- After the answer, write "Sources:" and the names of the sections you used, \
e.g. [TUTORIAL.md > C3. Layers from OPTIMADE databases].
- If the sections do not contain the answer, say "I could not find this in the MLM documentation." \
and suggest which part of the documentation to read or to ask the developers."""


@dataclass
class Section:
    """A piece of documentation: its file, heading path and text."""

    source: str
    title: str
    text: str

    @property
    def name(self) -> str:
        return f"{Path(self.source).name} > {self.title}"


@dataclass
class Answer:
    question: str
    text: str
    sources: list[Section]
    invalid_commands: list[tuple[str, str]] = field(default_factory=list)
    seconds: float = 0.0
    model: str = ""

    def __str__(self) -> str:
        lines = [self.text.strip()]
        for command, problem in self.invalid_commands:
            lines.append(f"\n!! Not a valid MLM command: `{command}` ({problem}). Check `mlm --help`.")
        return "\n".join(lines)


# --- documentation -------------------------------------------------------------------------
def repository_root() -> Path:
    """The repository the package runs from (the documents are not part of a wheel)."""
    return Path(__file__).resolve().parents[2]


def _split_markdown(source: str, text: str) -> list[Section]:
    sections: list[Section] = []
    path: list[str] = []
    body: list[str] = []
    in_code = False

    def flush() -> None:
        content = "\n".join(body).strip()
        if content and path:  # the document's own title (level 1) is left out of section names
            title = " > ".join(path[1:]) if len(path) > 1 else path[0]
            sections.extend(_split_long(source, title, content))
        body.clear()

    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        heading = re.match(r"^(#{1,4})\s+(.*)", line) if not in_code else None
        if heading:
            flush()
            level = len(heading.group(1))
            path[:] = path[:level - 1] + [heading.group(2).strip()]
            continue
        body.append(line)
    flush()
    return sections


def _split_long(source: str, title: str, text: str) -> list[Section]:
    """A section, or pieces of it at paragraph breaks (outside code blocks) of ~MAX_WORDS words."""
    if len(text.split()) <= MAX_WORDS:
        return [Section(source, title, text)]
    pieces, current, in_code = [], [], False
    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        current.append(line)
        if not in_code and not line.strip() and len(" ".join(current).split()) >= MAX_WORDS:
            pieces.append("\n".join(current).strip())
            current = []
    if "".join(current).strip():
        pieces.append("\n".join(current).strip())
    if len(pieces) == 1:
        return [Section(source, title, pieces[0])]
    return [Section(source, f"{title} ({number}/{len(pieces)})", piece) for number, piece in enumerate(pieces, start=1)]


def command_help_sections() -> list[Section]:
    """The ``--help`` text of ``mlm`` and of each of its commands."""
    import argparse

    from MLM.cli import build_parser

    parser = build_parser()
    sections = [Section("mlm --help", "mlm commands", parser.format_help())]
    for action in parser._actions:  # the sub-commands
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                sections.append(Section("mlm --help", f"mlm {name}", sub.format_help()))
    return sections


@lru_cache(maxsize=4)
def load_sections(root: Optional[str] = None) -> tuple[Section, ...]:
    """Every section of :data:`DOCUMENTS` (those found under ``root``) and of the command help."""
    base = Path(root) if root else repository_root()
    sections: list[Section] = []
    for document in DOCUMENTS:
        path = base / document
        if path.exists():
            sections.extend(_split_markdown(document, path.read_text(encoding="utf-8")))
    sections.extend(command_help_sections())
    return tuple(sections)


# --- retrieval (BM25) -------------------------------------------------------------------------
_STOP = set("""a an and are as at be by can do does for from has have how i if in into is it its me my of on or
so that the their them then there these this to use used using was we what when where which who why will with
you your""".split())


def _stem(word: str) -> str:
    """A light stemmer: planned, plans, planning -> plan; searches -> search."""
    if word.endswith(("ss", "us", "is")):  # class, status, axis
        return word
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            word = word[: -len(suffix)]
            if suffix in ("ing", "ed") and len(word) > 3 and word[-1] == word[-2]:  # planned -> plann -> plan
                word = word[:-1]
            return word
    return word


def tokens(text: str) -> list[str]:
    """Lower-case, lightly stemmed words; ``max_atoms`` / ``--max-atoms`` also give ``max`` and ``atoms``."""
    words = re.findall(r"[a-z0-9]+(?:[_-][a-z0-9]+)*", text.lower())
    out = []
    for word in words:
        if word not in _STOP:
            out.append(_stem(word))
        parts = re.split(r"[_-]", word)
        if len(parts) > 1:
            out.extend(_stem(part) for part in parts if part and part not in _STOP)
    return out


class Retriever:
    """BM25 over sections (title words count twice)."""

    def __init__(self, sections: Sequence[Section], k1: float = 1.5, b: float = 0.75) -> None:
        self.sections = list(sections)
        self.k1, self.b = k1, b
        self.documents = [Counter(tokens(s.title) * 2 + tokens(s.text)) for s in self.sections]
        self.lengths = [sum(d.values()) for d in self.documents]
        self.average = sum(self.lengths) / max(len(self.lengths), 1)
        frequency: Counter = Counter()
        for document in self.documents:
            frequency.update(document.keys())
        n = len(self.documents)
        self.idf = {term: math.log(1 + (n - count + 0.5) / (count + 0.5)) for term, count in frequency.items()}

    def search(self, question: str, k: int = 5) -> list[tuple[float, Section]]:
        """The ``k`` best (score, section) pairs for ``question``, best first."""
        query = tokens(question)
        scored = []
        for section, document, length in zip(self.sections, self.documents, self.lengths):
            score = 0.0
            for term in query:
                if term in document:
                    tf = document[term]
                    norm = 1 - self.b + self.b * length / self.average
                    score += self.idf[term] * tf * (self.k1 + 1) / (tf + self.k1 * norm)
            if score > 0:
                scored.append((score * SOURCE_WEIGHT.get(section.source, 1.0), section))
        scored.sort(key=lambda item: -item[0])
        return scored[:k]


@lru_cache(maxsize=4)
def _retriever(root: Optional[str] = None) -> Retriever:
    return Retriever(load_sections(root))


def retrieve(question: str, k: int = 5, root: Optional[str] = None) -> list[Section]:
    """The ``k`` sections that match ``question`` best."""
    return [section for _, section in _retriever(root).search(question, k)]


# --- checking commands -------------------------------------------------------------------------
def commands_in(text: str) -> list[str]:
    """``mlm ...`` / ``python -m MLM ...`` commands in a text (inline code or code lines)."""
    found = []
    for candidate in re.findall(r"`([^`\n]+)`", text) + text.splitlines():
        candidate = candidate.strip().strip("$ ").split("#")[0].strip()
        match = re.match(r"^(?:mlm|python -m MLM)\s+(.*)$", candidate)
        if match and match.group(1).strip():
            found.append(candidate)
    return list(dict.fromkeys(found))


def check_command(command: str) -> Optional[str]:
    """None if ``command`` parses with MLM's command line (placeholders such as RUN_DIR are
    fine), else what is wrong."""
    import contextlib
    import io

    from MLM.cli import build_parser

    arguments = re.sub(r"^(?:mlm|python -m MLM)\s+", "", command)
    arguments = arguments.replace("...", "").replace("\\", " ")
    try:
        words = shlex.split(arguments)
    except ValueError as error:
        return f"cannot split it: {error}"
    words = [w for w in words if not (w.startswith("[") or w.endswith("]") or "|" in w)]  # usage-style optional parts
    errors = io.StringIO()
    try:
        with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
            build_parser().parse_args(words)
    except SystemExit as stop:
        if stop.code in (0, None):  # --help
            return None
        message = errors.getvalue().strip().splitlines()
        return message[-1] if message else "invalid"
    return None


# --- the model -----------------------------------------------------------------------------------
def prompt(question: str, sections: Sequence[Section]) -> list[dict[str, str]]:
    """The chat messages sent to the model: the instructions, the sections and the question."""
    context = "\n\n".join(f"### [{s.name}]\n{s.text}" for s in sections)
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Documentation sections:\n\n{context}\n\nQuestion: {question}"}]


def _chat(messages: list[dict[str, str]], model: str, host: str, timeout: float, options: dict) -> str:
    request = urllib.request.Request(
        f"{host.rstrip('/')}/api/chat",
        data=json.dumps({"model": model, "messages": messages, "stream": False, "options": options}).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 (local server)
            return json.loads(response.read())["message"]["content"]
    except OSError as error:
        raise RuntimeError(f"no answer from Ollama at {host} ({error}). Start it with `ollama serve` and get a "
                           f"model with `ollama pull {model}`.") from error


def ask(question: str, model: str = DEFAULT_MODEL, host: str = DEFAULT_HOST, k: int = 5, timeout: float = 300.0,
        root: Optional[str] = None, temperature: float = 0.1) -> Answer:
    """Answer ``question`` from the documentation with a local model (Ollama)."""
    sections = retrieve(question, k, root)
    started = time.perf_counter()
    text = _chat(prompt(question, sections), model, host, timeout, {"temperature": temperature, "num_ctx": 8192})
    invalid = [(command, problem) for command in commands_in(text) if (problem := check_command(command))]
    return Answer(question, text, sections, invalid, time.perf_counter() - started, model)
