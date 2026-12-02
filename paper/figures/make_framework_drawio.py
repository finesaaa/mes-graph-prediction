"""Generate paper/figures/framework.drawio, the method overview figure of the manuscript.

Run: python paper/figures/make_framework_drawio.py
Open the result in draw.io to edit it, or export it with
  draw.io -x -f pdf --crop -o paper/figures/framework.pdf paper/figures/framework.drawio
"""

from pathlib import Path
from xml.sax.saxutils import quoteattr

OUT = Path(__file__).resolve().parent / "framework.drawio"

# soft pastel palette (fill, stroke)
GRAY = ("#F3F3F3", "#DADADA")
BLUE = ("#DAE8FC", "#6C8EBF")
GREEN = ("#D5E8D4", "#82B366")
YELLOW = ("#FFF2CC", "#D6B656")
ORANGE = ("#FFE6CC", "#D79B00")
WHITE = ("#FFFFFF", "#9A9A9A")
INK, MUTED, WARN, LINE = "#1A1A1A", "#6B6B6B", "#C0392B", "#555555"
FONT = "Helvetica"

cells = []
_n = [1]


def _id():
    _n[0] += 1
    return f"c{_n[0]}"


def box(x, y, w, h, html, pal=GRAY, dashed=False, size=13, shadow=True, arc=18, align="center"):
    i = _id()
    fill, stroke = pal
    st = ["rounded=1", f"arcSize={arc}", "whiteSpace=wrap", "html=1", f"fillColor={fill}", f"strokeColor={stroke}",
          f"fontColor={INK}", f"fontSize={size}", f"fontFamily={FONT}", f"align={align}", "verticalAlign=middle",
          "strokeWidth=1.5", "spacing=6"]
    if shadow:
        st.append("shadow=1")
    if dashed:
        st.append("dashed=1;dashPattern=6 4")
    cells.append(f'<mxCell id="{i}" value={quoteattr(html)} style="{";".join(st)};" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return i


def label(x, y, w, h, html, size=12, color=MUTED, align="left"):
    i = _id()
    st = ["text", "html=1", "whiteSpace=wrap", f"fontSize={size}", f"fontColor={color}", f"fontFamily={FONT}",
          f"align={align}", "verticalAlign=middle", "fontStyle=2"]
    cells.append(f'<mxCell id="{i}" value={quoteattr(html)} style="{";".join(st)};" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')


def arrow(src, dst, exit=None, entry=None, pts=None, dashed=False):
    i = _id()
    st = ["edgeStyle=orthogonalEdgeStyle", "rounded=1", "html=1", "endArrow=classic", "endFill=1", f"strokeColor={LINE}",
          "strokeWidth=1.5", "endSize=6"]
    if dashed:
        st.append("dashed=1")
    if exit:
        st.append(f"exitX={exit[0]};exitY={exit[1]};exitDx=0;exitDy=0")
    if entry:
        st.append(f"entryX={entry[0]};entryY={entry[1]};entryDx=0;entryDy=0")
    geo = '<mxGeometry relative="1" as="geometry">'
    if pts:
        geo += '<Array as="points">' + "".join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in pts) + "</Array>"
    geo += "</mxGeometry>"
    cells.append(f'<mxCell id="{i}" style="{";".join(st)};" edge="1" parent="1" source="{src}" target="{dst}">{geo}</mxCell>')


def b(t):
    return f"<b>{t}</b>"


def small(t, color=MUTED):
    return f"<font style='font-size:11px' color='{color}'>{t}</font>"


# ---------------------------------------------------------------- tier 1: from raw modalities to the patient graph
box(10, 10, 140, 44, b("Each patient <i>i</i>"), ORANGE, size=13)
inputs = []
for k, (name, sub) in enumerate([("Clinical", "tabular"), ("Genomic / molecular", "tabular"), ("WSI", "slide embedding"),
                                 ("CT / MRI", "radiomics"), ("Fundus / keywords", "embedding, text")]):
    inputs.append(box(10, 76 + k * 52, 140, 44, f"{name}<br>{small(sub)}", GRAY, size=12, shadow=False))

enc = box(185, 76, 150, 252,
          b("Encoder per modality") + "<br><br>median imputation<br>z-score<br>PCA to 64-d<br><br>" + small("fitted on the fit set, observed rows only", WARN),
          WHITE, dashed=True, size=12, shadow=False)
for k, i in enumerate(inputs):
    arrow(i, enc, entry=(0, (k * 52 + 22) / 252))

mat = box(370, 130, 180, 144,
          b("Per-patient features") + "<br>" + small("<i>z<sub>i</sub><sup>m</sup></i> for each modality <i>m</i>") +
          "<br>" + small("mask <i>a<sub>i</sub><sup>m</sup></i> = 1 observed, 0 missing"),
          BLUE)
arrow(enc, mat)

g1 = box(600, 30, 230, 140,
         b("Availability-aware similarity") + "<br>" + small("only modalities both patients observe") +
         "<br><i>s<sub>ij</sub><sup>m</sup></i> = cos(<i>z<sub>i</sub><sup>m</sup></i>, <i>z<sub>j</sub><sup>m</sup></i>)<br>" +
         small("no shared modality, no edge"), GREEN)
g2 = box(600, 250, 230, 140,
         b("Label-correlation weight") + "<br>" + small("mean absolute Pearson correlation of <i>z</i><sup>m</sup> with the target") +
         "<br><i>r<sub>m</sub></i><br>" + small("fit-set labels only", WARN), GREEN)
arrow(mat, g1, exit=(1, 0.5), entry=(0, 0.5))
arrow(mat, g2, exit=(1, 0.5), entry=(0, 0.5))

hyb = box(880, 130, 230, 160,
          b("Hybrid edge score") + "<br><i>e<sub>ij</sub></i> = &#8721;<sub><i>m</i>&#8712;<i>M<sub>ij</sub></i></sub> <i>w<sub>m</sub></i> <i>s<sub>ij</sub><sup>m</sup></i><br>" +
          "<i>w<sub>m</sub></i> = &#955;/|<i>M<sub>ij</sub></i>| + (1&#8722;&#955;) |<i>r<sub>m</sub></i>| / &#8721;|<i>r<sub>m'</sub></i>|<br>" +
          small("&#955; = 1 equal weights, &#955; = 0 correlation only"), YELLOW)
arrow(g1, hyb, exit=(1, 0.5), entry=(0, 0.2))
arrow(g2, hyb, exit=(1, 0.5), entry=(0, 0.8))

topk = box(1150, 150, 130, 120, b("Top-<i>k</i>") + "<br>sparsification<br>" + small("neighbours from the fit pool only"),
           WHITE, dashed=True, size=12, shadow=False)
arrow(hyb, topk)

graph = box(1320, 140, 150, 140,
            b("Patient graph") + "<br>" + small("nodes: patients") + "<br>" + small("edges: <i>e<sub>ij</sub></i>") +
            "<br>" + small("<i>k</i> = 10"), GRAY)
arrow(topk, graph)

# ---------------------------------------------------------------- tier 2: imputation, model, prediction
imp = box(300, 480, 300, 130,
          b("Graph-based imputation") + "<br>" + small("missing <i>z<sub>i</sub><sup>m</sup></i> = similarity-weighted mean of the <i>k</i> nearest fit patients that observe <i>m</i>") +
          "<br>" + small("<i>a<sub>i</sub><sup>m</sup></i> stays 0, so imputed values remain flagged"), YELLOW)
arrow(mat, imp, exit=(0.5, 1), entry=(0.25, 0))
arrow(graph, imp, exit=(0.5, 1), entry=(0.75, 0), pts=[(1395, 445), (525, 445)])

feat = box(650, 495, 210, 100, b("Complete feature matrix") + "<br>" + small("every modality filled") + "<br>" +
           small("mask <i>a<sub>i</sub></i> kept as input"), BLUE)
arrow(imp, feat)

gcn = box(915, 480, 250, 130,
          b("Availability-gated GCN") + "<br>" + small("gate: observed 1, imputed &#963;(&#945;<sub><i>m</i></sub>), missing 0") +
          "<br>" + small("2-layer GCN on the graph, skip connection"), GREEN)
arrow(feat, gcn)

pred = box(1215, 495, 200, 100, b("Prediction") + "<br>" + small("per patient, binary or 8-label"), ORANGE)
arrow(gcn, pred)

imb = box(915, 650, 250, 60, b("Imbalance handling") + "<br>" + small("class weights, resampling, threshold (fit nodes only)"),
          WHITE, dashed=True, size=12, shadow=False)
arrow(imb, gcn, entry=(0.5, 1), dashed=True)

label(10, 640, 760, 70,
      "Everything is fitted inside the training fold: encoders, correlations <i>r<sub>m</sub></i>, neighbour pools and resampling. "
      "Validation and test patients read from the training pool and never from each other.", size=12)

xml = ('<mxfile host="Electron" type="device"><diagram id="mesgraph" name="MES-Graph framework">'
       '<mxGraphModel dx="1500" dy="800" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" '
       'pageScale="1" pageWidth="1500" pageHeight="740" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
       + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
OUT.write_text(xml)
print("wrote", OUT, len(cells), "cells")
