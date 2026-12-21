"""Run the python blocks of a MyST page as test_docs_pages does and print
what each prints (with its time), to write the text blocks of a page:

    python docs/tools/runpage.py PAGE [--fill]

With --fill the text block after each python block that printed is
replaced (or inserted) with the output, in place; then put "..." where
the output varies (wall times, solver names). Runs in a temporary
directory. fempy must be importable (PYTHONPATH=.:$PYTHONPATH in the
repository).
"""
import contextlib
import io
import os
import re
import sys
import tempfile
import time

_FENCE = re.compile(r"^```[ \t]*(\S*)[^\n]*\n(.*?)^```[ \t]*$", re.M | re.S)


def main(path, fill=False):
    path = os.path.abspath(path)
    text = open(path, encoding="utf-8").read()
    ns = {"__name__": "__main__"}
    outs = []
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            for m in _FENCE.finditer(text):
                if m.group(1) != "python":
                    continue
                line = text.count("\n", 0, m.start()) + 1
                buf = io.StringIO()
                t0 = time.perf_counter()
                with contextlib.redirect_stdout(buf):
                    exec(compile(m.group(2), f"{path}:{line}", "exec"), ns)
                dt = time.perf_counter() - t0
                got = buf.getvalue()
                print(f"--- line {line} ({dt:.1f} s)", file=sys.stderr)
                print(got, end="", file=sys.stderr)
                outs.append((m, got))
        finally:
            os.chdir(cwd)
    if not fill:
        return
    # rebuild: after each python block, its text block (if any) replaced
    res, pos = [], 0
    for m, got in outs:
        res.append(text[pos:m.end()])
        pos = m.end()
        nxt = _FENCE.search(text, pos)
        has = (nxt is not None and nxt.group(1) == "text"
               and not text[pos:nxt.start()].strip())
        if has:
            pos = nxt.end()
        if got:
            res.append("\n\n```text\n" + got.rstrip("\n") + "\n```")
    res.append(text[pos:])
    open(path, "w", encoding="utf-8").write("".join(res))


if __name__ == "__main__":
    main(sys.argv[1], "--fill" in sys.argv)
