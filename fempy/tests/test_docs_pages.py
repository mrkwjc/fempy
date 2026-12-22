"""
The code of the documentation's pages: the ```python blocks of a page run
in order, in one namespace and a temporary directory, and what a block
prints must match the ```text block right after it. They are compared as
doctest compares: "..." stands for any text, and whitespace is
normalized. Pages without the repository's docs (an installed fempy) are
skipped.

The hand-written pages are also checked for their layout: lines of at
most 72 columns, and no line inside a paragraph that starts with a lone
token which MyST would read as markup (docs/tools/wrap.py wraps a page
so).
"""

import contextlib
import doctest
import io
import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[2] / "docs"
# the pages, each with the optional packages that its code needs
PAGES = {
    "getting-started.md": (),
    "guide/domains.md": ("gmsh",),
    "guide/models.md": (),
    "guide/coupled.md": (),
    "guide/derivatives.md": (),
    "guide/files.md": (),
    "guide/monitoring.md": (),
    "guide/applications.md": (),
    "guide/batches.md": (),
    "guide/extending.md": (),
}

# the info string's first word is the language: "{code-block}" fences
# (code that is shown, not run) are neither python nor text
_FENCE = re.compile(r"^```[ \t]*(\S*)[^\n]*\n(.*?)^```[ \t]*$", re.M | re.S)
_FLAGS = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE


def blocks(text):
    """[(code, expected output or None, line)]: the python blocks, each
    with the text block that follows it (only blank lines between)."""
    out, prev = [], None
    for m in _FENCE.finditer(text):
        lang, body = m.group(1), m.group(2)
        line = text.count("\n", 0, m.start()) + 1
        if lang == "python":
            out.append([body, None, line])
        elif lang == "text":
            if (prev is None or prev.group(1) != "python"
                    or text[prev.end():m.start()].strip()):
                raise ValueError(f"line {line}: a text block not right "
                                 "after a python block")
            out[-1][1] = body
        prev = m
    return out


def test_blocks():
    text = ("a\n```python\nprint(1)\n```\n\n```text\n1\n```\n"
            "```python\nx = 2\n```\nb\n```bash\nls\n```\n"
            "```{code-block} python\nshown()\n```\n")
    assert blocks(text) == [["print(1)\n", "1\n", 2], ["x = 2\n", None, 9]]
    with pytest.raises(ValueError, match="line 5"):
        blocks("```python\nx = 1\n```\nsome text\n```text\n1\n```\n")


@pytest.mark.parametrize("page", list(PAGES))
def test_page(page, tmp_path, monkeypatch):
    path = DOCS / page
    if not path.exists():
        pytest.skip("no docs (not run from the repository)")
    for module in PAGES[page]:
        pytest.importorskip(module)
    code = blocks(path.read_text(encoding="utf-8"))
    assert code, f"{page}: no python blocks"
    monkeypatch.chdir(tmp_path)
    namespace = {"__name__": "__main__"}
    check = doctest.OutputChecker()
    for source, want, line in code:
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            exec(compile(source, f"{page}:{line}", "exec"), namespace)
        got = printed.getvalue()
        if want is not None:
            assert check.check_output(want, got, _FLAGS), (
                f"{page}, the block at line {line} printed\n{got}\n"
                f"and the page shows\n{want}")
        else:
            assert not got, (f"{page}, the block at line {line} printed "
                             f"(the page shows nothing):\n{got}")


# the hand-written pages whose layout is checked (not the design notes)
FORMATTED = ("*.md", "guide/**/*.md", "theory/**/*.md")
WIDTH = 72
# a first word that starts a list, a definition, a quote, a heading or a
# setext underline, and the start of a list item
_MARKUP = re.compile(r"^([-+*:>=#]|\d+[.)])$")
_ITEM = re.compile(r"^\s*([-*+]|\d+[.)]) ")


def layout(text):
    """[(line, problem)]: the lines longer than WIDTH (unless one word, a
    long link, or a table row) and the lines inside a paragraph or list
    item that start with markup, outside code fences and $$ blocks."""
    out = []
    fence = math = False
    first = None              # the first line of the current block
    for n, line in enumerate(text.split("\n"), 1):
        s = line.strip()
        if s.startswith("```") or fence:
            fence ^= s.startswith("```")
            first = None
            continue
        if s.startswith("$$") or math:
            if s.startswith("$$"):
                math = not math if s == "$$" else False
            first = None
            continue
        if not s or s.startswith("|"):
            first = None
            continue
        if len(line) > WIDTH and " " in s:
            out.append((n, f"long ({len(line)})"))
        if first is None:
            first = line
        elif _MARKUP.match(s.split()[0]) and not (
                # a next item, after an item or an indented paragraph in it
                _ITEM.match(line)
                and (_ITEM.match(first) or first.startswith(" "))):
            out.append((n, f"starts with markup: {s!r}"))
    return out


def test_layout():
    text = ("para\n- not an item\n\n- item\n  text\n- item\n"
            "1. item\n\n  more of it\n- item\n\n```\n- code " + "x" * 80 + "\n```\n"
            "$$\n= math\n$$\n| " + "x " * 40 + "|\n"
            + "y" * 80 + "\n" + "z " * 40 + "\na\n= b\n# c\n")
    assert layout(text) == [
        (2, "starts with markup: '- not an item'"),
        (20, "long (80)"),
        (22, "starts with markup: '= b'"),
        (23, "starts with markup: '# c'")]


def formatted():
    return sorted({str(p.relative_to(DOCS)) for pattern in FORMATTED
                   for p in DOCS.glob(pattern)})


@pytest.mark.parametrize("page", formatted() or ["(no docs)"])
def test_page_layout(page):
    if not (DOCS / page).exists():
        pytest.skip("no docs (not run from the repository)")
    problems = layout((DOCS / page).read_text(encoding="utf-8"))
    assert not problems, f"{page}, rewrap with docs/tools/wrap.py:\n" + (
        "\n".join(f"  line {n}: {p}" for n, p in problems))


# the theory pages that list their symbols, after the common ones of the
# notation page
SYMBOLS = ("theory/laws/*.md", "theory/methods/*.md",
           "theory/verification.md")


def symbol_pages():
    return sorted({str(p.relative_to(DOCS)) for pattern in SYMBOLS
                   for p in DOCS.glob(pattern)})


@pytest.mark.parametrize("page", symbol_pages() or ["(no docs)"])
def test_page_symbols(page):
    if not (DOCS / page).exists():
        pytest.skip("no docs (not run from the repository)")
    text = (DOCS / page).read_text(encoding="utf-8")
    assert "\n## Symbols\n" in text, f"{page}: no section Symbols"
    assert "notation.md#common-symbols" in text, (
        f"{page}: the section Symbols does not link the common symbols")
