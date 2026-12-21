"""Wrap MyST pages at 72 columns, in place:

    python docs/tools/wrap.py PAGE [PAGE ...]

The lines of each paragraph and list item are joined and wrapped again,
so a page can be edited freely and then rewrapped. Code fences, $$ blocks,
headings, tables, colon-fence lines, quotes and targets are kept as they
are; list items get a hanging indent and indented paragraphs keep their
indent. No line starts with a lone token that MyST would read as markup
(a list marker, a definition, a quote, a heading, a table, a setext
line): the break moves one word earlier. A word longer than a line (a
link) stays whole on a line of its own.
"""
import re
import sys

WIDTH = 72
# a word that must not start a line
BAD = re.compile(r"^([-+*:>=#|]|\d+[.)])$")
# the start of a list item: indent, marker, text
ITEM = re.compile(r"^(\s*)([-*+] |\d+[.)] )(.*)$")


def wrap(words, first, rest):
    lines, cur, ind = [], [], first
    for w in words:
        trial = ind + " ".join(cur + [w])
        if cur and len(trial) > WIDTH:
            # never start the next line with a markup token
            carry = [w]
            while BAD.match(carry[0]) and len(cur) > 1:
                carry.insert(0, cur.pop())
            lines.append(ind + " ".join(cur))
            cur, ind = carry, rest
        else:
            cur.append(w)
    if cur:
        lines.append(ind + " ".join(cur))
    return lines


def verbatim(s):
    """A line kept as it is (s stripped): a heading, a table row, a
    colon fence, a quote or a target such as (label)=."""
    return (s.startswith(("#", "|", ":::", ">"))
            or re.match(r"^\(.*\)=$", s) is not None)


def reflow(text):
    out, block = [], None     # block: [words, first indent, rest indent]

    def flush():
        nonlocal block
        if block:
            out.extend(wrap(*block))
        block = None

    fence = math = False
    for line in text.split("\n"):
        s = line.strip()
        if fence or s.startswith("```"):
            flush()
            if s.startswith("```"):
                fence = not fence
            out.append(line)
        elif math or s.startswith("$$"):
            flush()
            if s.startswith("$$"):
                math = not math if s == "$$" else False
            out.append(line)
        elif not s or verbatim(s):
            flush()
            out.append(line)
        elif m := ITEM.match(line):
            flush()
            ind, marker, rest = m.groups()
            block = [rest.split(), ind + marker, ind + " " * len(marker)]
        elif block:
            block[0].extend(s.split())
        else:
            ind = line[:len(line) - len(line.lstrip())]
            block = [s.split(), ind, ind]
    flush()
    return "\n".join(out)


def main(paths):
    for path in paths:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        new = reflow(text)
        if new != text:
            with open(path, "w", encoding="utf-8") as f:
                f.write(new)
            print(f"{path}: rewrapped")


if __name__ == "__main__":
    main(sys.argv[1:])
