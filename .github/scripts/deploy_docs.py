"""Put a documentation build into the versioned site (docs.yml):

    python deploy_docs.py HTML SITE REF

HTML is the built pages, SITE the site so far (the gh-pages branch's
files), REF what was built: "main" goes to dev/; a release tag vX.Y.Z
goes to X.Y/ (a patch release replaces its minor version's pages), and to
stable/ too when X.Y is the newest minor version on the site. Then the
site's root gets versions.json (read by the version switcher in the
sidebar: stable, dev and the older minor versions), index.html (a
redirect to stable/, or to dev/ before the first release) and .nojekyll
(GitHub Pages then serves the folders starting with "_"). Other files at
the root (CNAME) are kept.
"""

import json
import re
import shutil
import sys
from pathlib import Path

REDIRECT = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>fempy documentation</title>
<meta http-equiv="refresh" content="0; url={0}">
<link rel="canonical" href="{0}">
</head>
<body><p>fempy's documentation: <a href="{0}">{0}</a></p></body>
</html>
"""


def minors(site):
    """The minor versions' folders in 'site': ((X, Y), "X.Y"), sorted."""
    found = []
    for path in site.iterdir():
        m = re.fullmatch(r"(\d+)\.(\d+)", path.name)
        if m and path.is_dir():
            found.append(((int(m[1]), int(m[2])), path.name))
    return sorted(found)


def put(html, folder):
    """The pages 'html' in 'folder' (its old content removed)."""
    if folder.exists():
        shutil.rmtree(folder)
    shutil.copytree(html, folder)


def versions(site):
    """The switcher's entries: stable, dev, then the older minor versions
    (newest first); each a folder, the version it holds and its title."""
    found = minors(site)
    entries = []
    if (site / "stable").is_dir() and found:
        newest = found[-1][1]
        entries.append({"folder": "stable", "version": newest,
                        "title": f"{newest} (stable)"})
        found = found[:-1]
    if (site / "dev").is_dir():
        entries.append({"folder": "dev", "version": "dev",
                        "title": "dev (main)"})
    entries += [{"folder": name, "version": name, "title": name}
                for _, name in reversed(found)]
    return entries


def deploy(html, site, ref):
    html, site = Path(html), Path(site)
    if not (html / "index.html").is_file():
        raise SystemExit(f"no documentation build in {html}")
    if ref == "main":
        put(html, site / "dev")
    else:
        m = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", ref)
        if not m:
            raise SystemExit(f"{ref!r}: neither main nor a release tag")
        minor = (int(m[1]), int(m[2]))
        put(html, site / f"{minor[0]}.{minor[1]}")
        if all(minor >= v for v, _ in minors(site)):
            put(html, site / "stable")
    entries = versions(site)
    (site / "versions.json").write_text(json.dumps(entries, indent=1) + "\n")
    start = "stable/" if (site / "stable").is_dir() else "dev/"
    (site / "index.html").write_text(REDIRECT.format(start))
    (site / ".nojekyll").touch()
    return entries


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    for entry in deploy(*sys.argv[1:]):
        print(entry["folder"], "->", entry["title"])
