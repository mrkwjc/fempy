"""
The outlines of the logo's glyphs, made once from the fonts and stored in
glyphs.json (make_logo.py reads them, so the logo needs no fonts):

  partial        TeX's bold math italic ∂ (cmmib10, \\boldsymbol\\partial;
                 AMS Type 1 fonts, SIL Open Font License)
  wordmark      "fempy" in Inter Medium (the Adwaita Sans variable font,
                 Inter's GNOME build, at weight 500; SIL Open Font
                 License); 'f_top' the height of its f, 'left' and
                 'right' its edges
  tagline        "Finite element method in Python, built on JAX" in Inter
                 Regular (the same font at weight 400), for the social
                 previews; 'left' and 'right' its edges

Units: the font size (em), baseline at y = 0; each glyph the 'codes' and
'vertices' of a matplotlib Path (1 MOVETO, 2 LINETO, 3 CURVE3, 4 CURVE4,
79 CLOSEPOLY).

Needs the fonts, fontTools and matplotlib:
    python docs/logo/glyphs.py
"""
import json
import tempfile
from pathlib import Path

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path as MPath
from matplotlib.textpath import TextPath

HERE = Path(__file__).parent
CMMIB = "/usr/share/texmf-dist/fonts/type1/public/amsfonts/cm/cmmib10.pfb"
ADWAITA = "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf"   # (variable)
WEIGHT = 500                                 # (Inter Medium)
TAGLINE = "Finite element method in Python, built on JAX"
TAG_WEIGHT = 400                             # (Inter Regular)


def tex_partial():
    """cmmib10's 'partialdiff' (1000 units / em) as a Path."""
    from fontTools.pens.recordingPen import RecordingPen
    from fontTools.t1Lib import T1Font
    f = T1Font(CMMIB)
    f.parse()
    pen = RecordingPen()
    f.getGlyphSet()["partialdiff"].draw(pen)
    verts, codes = [], []
    ops = {"moveTo": [MPath.MOVETO], "lineTo": [MPath.LINETO],
           "curveTo": [MPath.CURVE4] * 3, "qCurveTo": [MPath.CURVE3] * 2}
    for op, pts in pen.value:
        if op in ("closePath", "endPath"):
            verts.append(verts[-1])
            codes.append(MPath.CLOSEPOLY)
        else:
            verts += [(x / 1000, y / 1000) for x, y in pts]
            codes += ops[op]
    return MPath(np.array(verts), np.array(codes, np.uint8))


def inter(weight):
    """Adwaita Sans at the weight: (FontProperties, its temporary file's
    directory, kept alive by the caller)."""
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont
    t = TTFont(ADWAITA)
    instantiateVariableFont(t, {"wght": weight}, inplace=True)
    tmp = tempfile.TemporaryDirectory()
    f = Path(tmp.name) / "instance.ttf"
    t.save(f)
    return FontProperties(fname=f), tmp


def wordmark():
    """'fempy' in Inter Medium, and the height of its f."""
    prop, tmp = inter(WEIGHT)
    with tmp:
        word = TextPath((0, 0), "fempy", size=1.0, prop=prop)
        f_top = TextPath((0, 0), "f", size=1.0, prop=prop).get_extents().y1
    return word, f_top


def tagline():
    """TAGLINE in Inter Regular."""
    prop, tmp = inter(TAG_WEIGHT)
    with tmp:
        return TextPath((0, 0), TAGLINE, size=1.0, prop=prop)


def outline(p):
    return {"codes": [int(c) for c in p.codes],
            "vertices": [[round(float(x), 6), round(float(y), 6)]
                         for x, y in p.vertices]}


def main():
    word, f_top = wordmark()
    tag = tagline()
    ext = word.get_extents()
    data = {"about": __doc__.strip().splitlines()[0],
            "units": "em; baseline y = 0",
            "partial": outline(tex_partial()),
            "wordmark": dict(outline(word), f_top=round(float(f_top), 6),
                             left=round(float(ext.x0), 6),
                             right=round(float(ext.x1), 6)),
            "tagline": dict(outline(tag), text=TAGLINE,
                            left=round(float(tag.get_extents().x0), 6),
                            right=round(float(tag.get_extents().x1), 6))}
    f = HERE / "glyphs.json"
    f.write_text(json.dumps(data, separators=(",", ":")))
    print(f, f.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
