"""Generate paper/figures/framework_v2.drawio: one-picture overview of MES-Graph.

The patient graph is drawn as the centre of the figure instead of a chain of step boxes:
each patient is a small card whose four squares show which modalities are observed.

Run: python paper/figures/make_framework_v2_drawio.py
Export: draw.io -x -f pdf --crop -b 10 -o paper/figures/framework_v2.pdf paper/figures/framework_v2.drawio
"""

from pathlib import Path
from xml.sax.saxutils import quoteattr

OUT = Path(__file__).resolve().parent / "framework_v2.drawio"

GRAY = ("#F3F3F3", "#DADADA")
BLUE = ("#DAE8FC", "#6C8EBF")
GREEN = ("#D5E8D4", "#82B366")
YELLOW = ("#FFF2CC", "#D6B656")
ORANGE = ("#FFE6CC", "#D79B00")
WHITE = ("#FFFFFF", "#9A9A9A")
INK, MUTED, LINE, OBS = "#1A1A1A", "#6B6B6B", "#555555", "#6C8EBF"
FONT = "Helvetica"

cells, _n = [], [1]


def new_id():
    _n[0] += 1
    return f"c{_n[0]}"


def vertex(x, y, w, h, html="", pal=GRAY, dashed=False, size=13, shadow=False, arc=16, cid=None, valign="middle", extra=""):
    cid = cid or new_id()
    fill, stroke = pal
    st = ["rounded=1", f"arcSize={arc}", "whiteSpace=wrap", "html=1", f"fillColor={fill}", f"strokeColor={stroke}",
          f"fontColor={INK}", f"fontSize={size}", f"fontFamily={FONT}", "align=center", f"verticalAlign={valign}",
          "strokeWidth=1.5", "spacing=6"]
    if shadow:
        st.append("shadow=1")
    if dashed:
        st.append("dashed=1;dashPattern=6 4")
    if extra:
        st.append(extra)
    cells.append(f'<mxCell id="{cid}" value={quoteattr(html)} style="{";".join(st)};" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return cid


def text(x, y, w, h, html, size=12, color=MUTED, align="left", italic=False):
    cid = new_id()
    st = ["text", "html=1", "whiteSpace=wrap", f"fontSize={size}", f"fontColor={color}", f"fontFamily={FONT}",
          f"align={align}", "verticalAlign=middle"] + (["fontStyle=2"] if italic else [])
    cells.append(f'<mxCell id="{cid}" value={quoteattr(html)} style="{";".join(st)};" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')


def edge(src, dst, color=LINE, width=1.6, arrow=True, ortho=True, dashed=False, exit=None, entry=None, curved=False):
    cid = new_id()
    st = ["html=1", f"endArrow={'classic' if arrow else 'none'}", "endFill=1", f"strokeColor={color}",
          f"strokeWidth={width}", "endSize=6"]
    if ortho:
        st += ["edgeStyle=orthogonalEdgeStyle", "rounded=1"]
    if curved:
        st.append("curved=1")
    if dashed:
        st.append("dashed=1")
    if exit:
        st.append(f"exitX={exit[0]};exitY={exit[1]};exitDx=0;exitDy=0")
    if entry:
        st.append(f"entryX={entry[0]};entryY={entry[1]};entryDx=0;entryDy=0")
    cells.append(f'<mxCell id="{cid}" style="{";".join(st)};" edge="1" parent="1" source="{src}" target="{dst}">'
                 f'<mxGeometry relative="1" as="geometry"/></mxCell>')


b = lambda t: f"<b>{t}</b>"
small = lambda t, c=MUTED: f"<font style='font-size:11px' color='{c}'>{t}</font>"

# ------------------------------------------------------------------ left: modalities and encoders
pills = []
for k, (n, s) in enumerate([("Clinical", "tabular"), ("Genomic", "molecular"), ("WSI", "slide embedding"), ("CT / MRI", "radiomics")]):
    pills.append(vertex(10, 150 + k * 62, 140, 48, f"{n}<br>{small(s)}", GRAY, size=12))
enc = vertex(190, 190, 120, 124, b("Modality encoders") + "<br>" + small("one per modality") + "<br>" + small("fit set only", "#C0392B"), BLUE, size=12, shadow=True)
for k, p in enumerate(pills):
    edge(p, enc, entry=(0, (k * 62 + 24 - 40) / 124 if 0 <= (k * 62 - 16) / 124 <= 1 else 0.5))

# ------------------------------------------------------------------ centre: the patient graph
CX, CY, CW, CH = 350, 40, 720, 520
canvas = vertex(CX, CY, CW, CH, "", WHITE, dashed=True, arc=4, cid="canvas")
text(CX + 16, CY + 8, 360, 26, b("Patient similarity graph"), size=14, color=INK)
edge(enc, canvas, entry=(0, 0.42))

# (name, x, y, availability [clin, gen, wsi, ct], kind)
P = {
    "A": (385, 100, [1, 1, 1, 1], "fit"), "B": (545, 80, [1, 1, 0, 1], "fit"), "C": (715, 110, [1, 1, 1, 0], "fit"),
    "D": (880, 95, [1, 1, 1, 1], "fit"), "E": (440, 240, [1, 1, 1, 0], "fit"), "F": (610, 250, [1, 1, 1, 1], "fit"),
    "G": (790, 235, [1, 0, 1, 1], "fit"), "T1": (690, 395, [1, 1, 1, 0], "test"), "T2": (900, 365, [1, 1, 0, 1], "test"),
}
ids = {k: new_id() for k in P}
fit_edges = [("A", "B"), ("B", "C"), ("C", "D"), ("A", "E"), ("B", "E"), ("B", "F"), ("C", "F"), ("C", "G"), ("D", "G"), ("E", "F"), ("F", "G")]
for a_, b_ in fit_edges:
    edge(ids[a_], ids[b_], color="#BDBDBD", width=2.2, arrow=False, ortho=False)
for a_, b_ in [("F", "T1"), ("G", "T1"), ("G", "T2"), ("D", "T2")]:
    edge(ids[a_], ids[b_], color="#D79B00", width=2.2, arrow=True, ortho=False)

sq_ids = {}
for name, (x, y, av, kind) in P.items():
    vertex(x, y, 86, 58, "", BLUE if kind == "fit" else ORANGE, cid=ids[name], arc=14, shadow=True)
    text(x + 6, y + 3, 74, 20, f"patient <i>{name.lower()}</i>" if kind == "fit" else f"new patient <i>{name.lower()}</i>", size=10, color=MUTED, align="center")
    for q, a in enumerate(av):
        hl = (name == "E" and q == 3)
        pal = YELLOW if hl else ((OBS, "#FFFFFF") if a else ("#FFFFFF", "#9A9A9A"))
        sq_ids[(name, q)] = vertex(x + 11 + q * 18, y + 30, 14, 14, "", pal, dashed=not a, arc=12)

# imputation call-out on patient e
call = vertex(CX + 40, CY + 350, 210, 62, b("Missing CT, imputed") + "<br>" + small("weighted mean of the CT of the most similar fit patients"), YELLOW, size=12, shadow=True)
edge(call, sq_ids[("E", 3)], color="#D6B656", dashed=True, ortho=False)
text(CX + 24, CY + 484, 680, 24, small("Test patients read from fit patients only and are never linked to each other.", MUTED), size=11, italic=True)

# legend
lx, ly = CX + 24, CY + 452
vertex(lx, ly + 4, 22, 14, "", BLUE, arc=20)
text(lx + 28, ly, 70, 22, "fit patient", size=11)
vertex(lx + 110, ly + 4, 22, 14, "", ORANGE, arc=20)
text(lx + 138, ly, 90, 22, "val / test patient", size=11)
vertex(lx + 250, ly + 5, 12, 12, "", (OBS, "#FFFFFF"), arc=12)
text(lx + 266, ly, 60, 22, "observed", size=11)
vertex(lx + 330, ly + 5, 12, 12, "", ("#FFFFFF", "#9A9A9A"), dashed=True, arc=12)
text(lx + 346, ly, 50, 22, "missing", size=11)

# edge-score formula, one line under the graph
form = vertex(CX, CY + CH + 20, CW, 62,
              b("Edge score") + "&nbsp;&nbsp; <i>e<sub>ij</sub></i> = &#8721;<sub><i>m</i>&#8712;<i>M<sub>ij</sub></i></sub> <i>w<sub>m</sub></i> cos(<i>z<sub>i</sub><sup>m</sup></i>, <i>z<sub>j</sub><sup>m</sup></i>)"
              "<br>" + small("only modalities both patients observe &#183; weights mix equal and label-correlation &#183; top-<i>k</i> neighbours from the fit pool"),
              GREEN, size=13, shadow=True)
edge(form, canvas, exit=(0.5, 0), entry=(0.5, 1), arrow=False, ortho=False, color="#82B366", dashed=True)

# ------------------------------------------------------------------ right: model and prediction
imb = vertex(1130, 20, 200, 64, b("Imbalance-aware loss") + "<br>" + small("class weights, resampling"), WHITE, dashed=True, size=12)
gcn = vertex(1130, 130, 200, 140, b("Availability-gated GCN") + "<br>" + small("observed, imputed and missing modalities are gated differently"), GREEN, size=13, shadow=True)
pred = vertex(1130, 330, 200, 80, b("Prediction") + "<br>" + small("one outcome per patient"), ORANGE, size=13, shadow=True)
edge(canvas, gcn, exit=(1, 0.42), entry=(0, 0.5))
edge(imb, gcn, dashed=True)
edge(gcn, pred)

xml = ('<mxfile host="Electron" type="device"><diagram id="mesgraph2" name="MES-Graph framework v2">'
       '<mxGraphModel dx="1400" dy="700" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" '
       'pageScale="1" pageWidth="1400" pageHeight="700" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
       + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
OUT.write_text(xml)
print("wrote", OUT, len(cells), "cells")
