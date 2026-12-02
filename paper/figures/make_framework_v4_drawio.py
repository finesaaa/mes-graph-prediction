"""Generate paper/figures/framework_v4.drawio: journal-style method figure for MES-Graph.

Three panels on a white background, drawn with glyphs instead of text boxes:
  (a) modality-specific encoding: icons -> encoders psi_m -> embedding vectors z_i^m and mask a_i
  (b) availability-aware patient graph: pair-level edge score, inductive top-k graph, graph imputation
  (c) gated graph network: phi_m -> gates -> concatenation -> h_i -> GCN -> [h || u || a] -> y_hat
Each modality keeps one colour in every panel. Notation follows Section 4 of main.tex.

Run:    python paper/figures/make_framework_v4_drawio.py
Export: draw.io -x -f pdf --crop -b 6 -o paper/figures/framework_v4.pdf paper/figures/framework_v4.drawio
"""

from pathlib import Path
from xml.sax.saxutils import quoteattr

OUT = Path(__file__).resolve().parent / "framework_v4.drawio"
FONT = "Helvetica"
INK, MUTED, GRID = "#222222", "#6E6E6E", "#BDBDBD"
# one colour per modality (muted, colour-blind friendly), plus a light tint for imputed values
MOD = [("clin", "#4C72B0", "#C9D6EC"), ("gen", "#55A868", "#CDE6D3"), ("wsi", "#C44E52", "#F0C9CA"), ("ct", "#DD8452", "#F6D7BF")]
HCOL, UCOL = "#8172B3", "#3A9C9C"

cells, _n = [], [1]


def nid():
    _n[0] += 1
    return f"c{_n[0]}"


def shape(x, y, w, h, fill="#FFFFFF", stroke=INK, sw=1, style="rounded=0", dashed=False, html="", size=13, font=INK, extra=""):
    i = nid()
    st = [style, "whiteSpace=wrap", "html=1", f"fillColor={fill}", f"strokeColor={stroke}", f"strokeWidth={sw}",
          f"fontFamily={FONT}", f"fontSize={size}", f"fontColor={font}", "align=center", "verticalAlign=middle"]
    if dashed:
        st.append("dashed=1;dashPattern=3 2")
    if extra:
        st.append(extra)
    cells.append(f'<mxCell id="{i}" value={quoteattr(html)} style="{";".join(st)};" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return i


def text(x, y, w, h, html, size=13, color=INK, align="center", bold=False, valign="middle"):
    i = nid()
    st = ["text", "html=1", "whiteSpace=wrap", f"fontFamily={FONT}", f"fontSize={size}", f"fontColor={color}",
          f"align={align}", f"verticalAlign={valign}", "spacing=0"] + (["fontStyle=1"] if bold else [])
    cells.append(f'<mxCell id="{i}" value={quoteattr(html)} style="{";".join(st)};" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return i


def line(x1, y1, x2, y2, color=INK, sw=1.2, arrow=True, dashed=False, pts=None, label="", curved=False):
    i = nid()
    st = ["html=1", f"endArrow={'block' if arrow else 'none'}", "endFill=1", "endSize=5", f"strokeColor={color}",
          f"strokeWidth={sw}", f"fontFamily={FONT}", "fontSize=12", f"fontColor={INK}", "labelBackgroundColor=#FFFFFF"]
    if dashed:
        st.append("dashed=1;dashPattern=4 3")
    if curved:
        st.append("curved=1")
    geo = f'<mxGeometry relative="1" as="geometry"><mxPoint x="{x1}" y="{y1}" as="sourcePoint"/><mxPoint x="{x2}" y="{y2}" as="targetPoint"/>'
    if pts:
        geo += '<Array as="points">' + "".join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in pts) + "</Array>"
    geo += "</mxGeometry>"
    cells.append(f'<mxCell id="{i}" value={quoteattr(label)} style="{";".join(st)};" edge="1" parent="1">{geo}</mxCell>')


def link(a, b, color=GRID, sw=1.5, arrow=False, dashed=False):
    i = nid()
    st = ["html=1", f"endArrow={'block' if arrow else 'none'}", "endFill=1", "endSize=5", f"strokeColor={color}", f"strokeWidth={sw}"]
    if dashed:
        st.append("dashed=1;dashPattern=4 3")
    cells.append(f'<mxCell id="{i}" style="{";".join(st)};" edge="1" parent="1" source="{a}" target="{b}"><mxGeometry relative="1" as="geometry"/></mxCell>')


def vec(x, y, n, color, cw=12, ch=14, missing=False, imputed=False, tint=None, vertical=False):
    """Embedding vector drawn as a row (or column) of small cells."""
    for k in range(n):
        cx, cy = (x, y + k * (ch + 1)) if vertical else (x + k * (cw + 1), y)
        if missing:
            shape(cx, cy, cw, ch, "#FFFFFF", "#9E9E9E", dashed=True)
        elif imputed:
            shape(cx, cy, cw, ch, tint, color, dashed=True)
        else:
            shape(cx, cy, cw, ch, color, "#FFFFFF", sw=1)


def trapezoid(x, y, w, h, fill, stroke, html="", size=12):
    # wide side on the left, narrow on the right: a learned projection
    return shape(x, y, w, h, fill, stroke, style="shape=trapezoid;perimeter=trapezoidPerimeter;size=0.22;direction=south",
                 html=html, size=size)


I = lambda t: f"<i>{t}</i>"
sub = lambda a, s: f"{a}<sub>{s}</sub>"

# ======================================================================= (a) encoding
text(8, 6, 330, 24, "(a) Modality-specific encoding", size=15, bold=True, align="left")
rows_y = [70, 135, 200, 265]
names = ["Clinical", "Genomic", "WSI", "CT / MRI"]
for r, ((m, col, tint), y) in enumerate(zip(MOD, rows_y)):
    # icons
    if m == "clin":
        for a in range(3):
            for c in range(3):
                shape(18 + c * 15, y - 4 + a * 10, 14, 9, tint if a else col, "#FFFFFF")
    elif m == "gen":
        for k, hgt in enumerate([14, 26, 10, 22, 30, 16, 24]):
            shape(18 + k * 6.5, y + 26 - hgt, 4, hgt, col, col)
    elif m == "wsi":
        shape(16, y - 6, 48, 34, tint, col, style="rounded=1;arcSize=20")
        for (dx, dy) in [(8, 4), (22, 10), (34, 3), (12, 18), (30, 20), (40, 14)]:
            shape(16 + dx, y - 6 + dy, 6, 6, col, col, style="ellipse")
    else:
        shape(18, y - 7, 44, 36, tint, col, style="ellipse")
        shape(30, y + 1, 18, 18, "#FFFFFF", col, style="ellipse")
    text(6, y + 32, 70, 14, names[r], size=11, color=MUTED)
    trapezoid(92, y - 2, 30, 30, tint, col)
    line(68, y + 12, 90, y + 12)
    line(124, y + 12, 146, y + 12)
    vec(148, y + 5, 6, col, missing=(m == "ct"))
    shape(250, y + 5, 14, 14, INK if m != "ct" else "#FFFFFF", INK, sw=1)
    text(268, y + 4, 20, 16, "1" if m != "ct" else "0", size=11, color=MUTED, align="left")
text(84, 40, 46, 18, f"<i>&#968;</i><sub><i>m</i></sub>", size=14)
text(148, 40, 80, 18, f"{I('z')}<sub>{I('i')}</sub><sup>{I('m')}</sup>", size=14)
text(240, 40, 40, 18, f"{I('a')}<sub>{I('i')}</sub><sup>{I('m')}</sup>", size=14)
text(148, 286, 90, 14, "missing", size=10, color=MUTED, align="center")
text(8, 330, 300, 30, f"fitted on the fit set &#119979;, rows with {I('a')}<sub>{I('i')}</sub><sup>{I('m')}</sup> = 1 only", size=11, color=MUTED, align="left")

line(318, 20, 318, 360, color="#DDDDDD", sw=1, arrow=False)

# ======================================================================= (b) graph
text(332, 6, 460, 24, "(b) Availability-aware patient graph", size=15, bold=True, align="left")
pyr = [70, 115, 160, 205]
avail_i, avail_j = [1, 1, 1, 0], [1, 0, 1, 1]
xi, xj = 348, 476
text(xi, 44, 51, 18, I("i"), size=14)
text(xj, 44, 51, 18, I("j"), size=14)
for r, ((m, col, tint), y) in enumerate(zip(MOD, pyr)):
    vec(xi, y, 4, col, missing=not avail_i[r])
    vec(xj, y, 4, col, missing=not avail_j[r])
    if avail_i[r] and avail_j[r]:
        line(xi + 54, y + 7, xj - 2, y + 7, color=col, sw=1.4, arrow=False,
             label=f"&nbsp;{I('w')}<sub>{I('m')}</sub> {I('s')}<sub>{I('ij')}</sub><sup>{I('m')}</sup>&nbsp;")
    else:
        text(xi + 54, y, xj - xi - 56, 14, "&#215;", size=13, color="#B0B0B0")
text(332, 232, 225, 22, f"{I('e')}<sub>{I('ij')}</sub> = &#8721;<sub>{I('m')}&#8712;{I('M')}<sub>{I('ij')}</sub></sub> {I('w')}<sub>{I('m')}</sub> {I('s')}<sub>{I('ij')}</sub><sup>{I('m')}</sup>", size=15)
text(332, 258, 225, 20, f"{I('s')}<sub>{I('ij')}</sub><sup>{I('m')}</sup> = cos({I('z')}<sub>{I('i')}</sub><sup>{I('m')}</sup>, {I('z')}<sub>{I('j')}</sub><sup>{I('m')}</sup>)", size=12, color=MUTED)
text(332, 280, 225, 20, f"{I('w')}<sub>{I('m')}</sub> = &#955;/|{I('M')}<sub>{I('ij')}</sub>| + (1&#8722;&#955;) |{I('r')}<sub>{I('m')}</sub>| / &#8721;|{I('r')}<sub>{I('m')}'</sub>|", size=12, color=MUTED)
text(332, 302, 225, 20, f"{I('r')}<sub>{I('m')}</sub>: label correlation on &#119979;", size=12, color=MUTED)

line(562, 196, 600, 196, sw=1.4)
text(560, 176, 42, 16, f"top-{I('k')}", size=12)

# graph: fit pool (filled), test nodes (open, bold), node i incomplete (dashed)
N = {"n1": (618, 78), "n2": (690, 64), "n3": (764, 92), "n4": (606, 154), "i": (684, 150), "n5": (762, 170),
     "n6": (630, 232), "n7": (720, 236), "t1": (646, 312), "t2": (760, 300)}
R = 13
nid_ = {k: nid() for k in N}
fit_e = [("n1", "n2", 2.2), ("n2", "n3", 1.4), ("n1", "n4", 1.6), ("n4", "i", 1.4), ("n3", "n5", 2.0), ("n4", "n6", 1.8),
         ("i", "n6", 1.2), ("n5", "n7", 1.6), ("n6", "n7", 2.2)]
for a, b_, w in fit_e:
    cells.append(f'<mxCell id="{nid()}" style="html=1;endArrow=none;strokeColor={GRID};strokeWidth={w};" edge="1" parent="1" source="{nid_[a]}" target="{nid_[b_]}"><mxGeometry relative="1" as="geometry"/></mxCell>')
ct_col = MOD[3][1]
for a in ["n2", "n5", "n7"]:   # donors that observe CT: imputation flows into node i
    cells.append(f'<mxCell id="{nid()}" style="html=1;endArrow=block;endFill=1;endSize=5;strokeColor={ct_col};strokeWidth=1.8;dashed=1;dashPattern=4 3;" edge="1" parent="1" source="{nid_[a]}" target="{nid_["i"]}"><mxGeometry relative="1" as="geometry"/></mxCell>')
for a, b_ in [("n6", "t1"), ("n7", "t1"), ("n7", "t2"), ("n5", "t2")]:
    cells.append(f'<mxCell id="{nid()}" style="html=1;endArrow=block;endFill=1;endSize=5;strokeColor={INK};strokeWidth=1.3;" edge="1" parent="1" source="{nid_[a]}" target="{nid_[b_]}"><mxGeometry relative="1" as="geometry"/></mxCell>')
for k, (x, y) in N.items():
    if k.startswith("t"):
        st = f"ellipse;html=1;fillColor=#FFFFFF;strokeColor={INK};strokeWidth=2;fontFamily={FONT};fontSize=12;fontStyle=2"
        lab = "t"
    elif k == "i":
        st = f"ellipse;html=1;fillColor=#E8EEF7;strokeColor={INK};strokeWidth=1.6;dashed=1;dashPattern=3 2;fontFamily={FONT};fontSize=13;fontStyle=2"
        lab = "i"
    else:
        st = f"ellipse;html=1;fillColor=#E8EEF7;strokeColor={MOD[0][1]};strokeWidth=1.3;"
        lab = ""
    cells.append(f'<mxCell id="{nid_[k]}" value="{lab}" style="{st};" vertex="1" parent="1"><mxGeometry x="{x - R}" y="{y - R}" width="{2 * R}" height="{2 * R}" as="geometry"/></mxCell>')
text(590, 36, 120, 18, f"fit pool &#119979;", size=12, color=MUTED, align="left")
text(690, 326, 110, 18, "test patients", size=12, color=MUTED, align="left")
text(700, 118, 90, 22, f"{I('z&#770;')}<sub>{I('i')}</sub><sup>ct</sup>", size=13, color=ct_col, align="left")
text(574, 342, 230, 20, f"{I('z&#770;')}<sub>{I('i')}</sub><sup>{I('m')}</sup> = &#8721;<sub>{I('j')}</sub> {I('e&#771;')}<sub>{I('ij')}</sub> {I('z')}<sub>{I('j')}</sub><sup>{I('m')}</sup> / &#8721;<sub>{I('j')}</sub> {I('e&#771;')}<sub>{I('ij')}</sub>", size=12, color=MUTED)

line(812, 20, 812, 360, color="#DDDDDD", sw=1, arrow=False)

# ======================================================================= (c) network
text(826, 6, 380, 24, "(c) Availability-gated graph network", size=15, bold=True, align="left")
cy = [70, 115, 160, 205]
for r, ((m, col, tint), y) in enumerate(zip(MOD, cy)):
    vec(830, y, 4, col, imputed=(m == "ct"), tint=tint)
    trapezoid(890, y - 2, 26, 18, tint, col)
    line(883, y + 7, 888, y + 7, arrow=False)
    line(917, y + 7, 928, y + 7)
    shape(930, y - 3, 20, 20, "#FFFFFF", INK, style="ellipse", html="&#215;", size=13)
    # gated encodings converge to the concatenated vector
    line(951, y + 7, 974, 98 + r * 34 + 15, sw=1)
text(822, 40, 66, 18, f"{I('z&#770;')}<sub>{I('i')}</sub><sup>{I('m')}</sup>", size=14)
text(884, 40, 40, 18, f"<i>&#966;</i><sub><i>m</i></sub>", size=14)
text(922, 40, 40, 18, f"{I('g')}<sub>{I('i')}</sub><sup>{I('m')}</sup>", size=14)
text(822, 228, 140, 34, f"{I('g')}<sub>{I('i')}</sub><sup>{I('m')}</sup> = {I('a')}<sub>{I('i')}</sub><sup>{I('m')}</sup> + (1&#8722;{I('a')}<sub>{I('i')}</sub><sup>{I('m')}</sup>)&#963;(&#945;<sub>{I('m')}</sub>)", size=11, color=MUTED, align="left")
for r, (m, col, tint) in enumerate(MOD):
    shape(976, 98 + r * 34, 16, 32, col, "#FFFFFF")
text(966, 72, 36, 20, "&#8853;", size=16)
line(994, 166, 1004, 166)
trapezoid(1006, 136, 34, 60, "#EFEFEF", "#8C8C8C")
line(1042, 166, 1054, 166)
for k in range(6):
    shape(1056, 124 + k * 14, 14, 13, HCOL, "#FFFFFF")
text(1048, 102, 30, 18, f"{I('h')}<sub>{I('i')}</sub>", size=14)
# GCN block with a small graph glyph
gb = shape(1092, 128, 84, 76, "#FFFFFF", INK, sw=1.2, style="rounded=1;arcSize=10")
for (dx, dy) in [(14, 18), (42, 12), (66, 24), (26, 44), (56, 48)]:
    shape(1092 + dx - 5, 128 + dy - 5, 10, 10, "#E8EEF7", MOD[0][1], style="ellipse")
for (a, b_) in [((14, 18), (42, 12)), ((42, 12), (66, 24)), ((14, 18), (26, 44)), ((26, 44), (56, 48)), ((66, 24), (56, 48))]:
    line(1092 + a[0], 128 + a[1], 1092 + b_[0], 128 + b_[1], color=GRID, sw=1, arrow=False)
text(1092, 182, 84, 18, "GCN &#215; 2", size=12)
line(1072, 166, 1090, 166)
text(1100, 92, 80, 34, f"{I('A')} from (b)", size=11, color=MUTED)
line(1134, 116, 1134, 126, arrow=True)
# head: [h || u || a] -> sigma -> y_hat
line(1134, 206, 1134, 262, label=f"{I('u')}<sub>{I('i')}</sub>")
line(1063, 210, 1063, 262, label="skip")
shape(1040, 266, 40, 16, HCOL, "#FFFFFF")
shape(1081, 266, 60, 16, UCOL, "#FFFFFF")
shape(1142, 266, 22, 16, INK, "#FFFFFF")
text(1040, 284, 126, 16, f"[{I('h')}<sub>{I('i')}</sub> &#8214; {I('u')}<sub>{I('i')}</sub> &#8214; {I('a')}<sub>{I('i')}</sub>]", size=12, color=MUTED)
line(1102, 302, 1102, 318)
shape(1088, 320, 28, 28, "#FFFFFF", INK, style="ellipse", html="&#963;", size=13)
line(1118, 334, 1140, 334)
text(1142, 322, 50, 24, f"{I('y&#770;')}<sub>{I('i')}</sub>", size=15, align="left")
text(826, 296, 210, 54, f"&#8466; = class-weighted BCE,<br>&#946;<sub>{I('l')}</sub> = {I('n')}<sub>{I('l')}</sub><sup>&#8722;</sup> / {I('n')}<sub>{I('l')}</sub><sup>+</sup>", size=12, color=MUTED, align="left")

xml = ('<mxfile host="Electron" type="device"><diagram id="mesgraph4" name="MES-Graph framework v4">'
       '<mxGraphModel dx="1200" dy="380" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" '
       'pageScale="1" pageWidth="1200" pageHeight="380" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
       + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
OUT.write_text(xml)
print("wrote", OUT, len(cells), "cells")
