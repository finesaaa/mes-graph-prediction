"""Generate paper/figures/framework_v3.drawio: full-width overview figure for the manuscript.

Three rows, read top to bottom:
  1 fold-wise modality encoding
  2 availability- and correlation-aware graph (pair-level edge score, inductive top-k graph, imputation)
  3 availability-gated graph network, objective and protocol
Notation matches Section 4 of main.tex.

Run:    python paper/figures/make_framework_v3_drawio.py
Export: draw.io -x -f pdf --crop -b 10 -o paper/figures/framework_v3.pdf paper/figures/framework_v3.drawio
"""

from pathlib import Path
from xml.sax.saxutils import quoteattr

OUT = Path(__file__).resolve().parent / "framework_v3.drawio"

GRAY = ("#F3F3F3", "#DADADA")
BLUE = ("#DAE8FC", "#6C8EBF")
GREEN = ("#D5E8D4", "#82B366")
YELLOW = ("#FFF2CC", "#D6B656")
ORANGE = ("#FFE6CC", "#D79B00")
WHITE = ("#FFFFFF", "#9A9A9A")
ZONE = ("#FAFAFA", "#E3E3E3")
INK, MUTED, WARN, LINE, OBS = "#1A1A1A", "#6B6B6B", "#C0392B", "#555555", "#6C8EBF"
FONT = "Helvetica"

cells, _n = [], [1]


def new_id():
    _n[0] += 1
    return f"c{_n[0]}"


def vertex(x, y, w, h, html="", pal=GRAY, dashed=False, size=12, shadow=False, arc=14, cid=None, sw=1.5, align="center", valign="middle", spacing=6):
    cid = cid or new_id()
    fill, stroke = pal
    st = ["rounded=1", f"arcSize={arc}", "whiteSpace=wrap", "html=1", f"fillColor={fill}", f"strokeColor={stroke}",
          f"fontColor={INK}", f"fontSize={size}", f"fontFamily={FONT}", f"align={align}", f"verticalAlign={valign}",
          f"strokeWidth={sw}", f"spacing={spacing}"]
    if shadow:
        st.append("shadow=1")
    if dashed:
        st.append("dashed=1;dashPattern=6 4")
    cells.append(f'<mxCell id="{cid}" value={quoteattr(html)} style="{";".join(st)};" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return cid


def text(x, y, w, h, html, size=12, color=MUTED, align="left", italic=False, valign="middle"):
    cid = new_id()
    st = ["text", "html=1", "whiteSpace=wrap", f"fontSize={size}", f"fontColor={color}", f"fontFamily={FONT}",
          f"align={align}", f"verticalAlign={valign}", "spacing=0"] + (["fontStyle=2"] if italic else [])
    cells.append(f'<mxCell id="{cid}" value={quoteattr(html)} style="{";".join(st)};" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')


def edge(src, dst, color=LINE, width=1.6, arrow=True, ortho=True, dashed=False, exit=None, entry=None, pts=None):
    cid = new_id()
    st = ["html=1", f"endArrow={'classic' if arrow else 'none'}", "endFill=1", f"strokeColor={color}", f"strokeWidth={width}", "endSize=6"]
    if ortho:
        st += ["edgeStyle=orthogonalEdgeStyle", "rounded=1"]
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
    cells.append(f'<mxCell id="{cid}" style="{";".join(st)};" edge="1" parent="1" source="{src}" target="{dst}">{geo}</mxCell>')


b = lambda t: f"<b>{t}</b>"
small = lambda t, c=MUTED: f"<font style='font-size:11px' color='{c}'>{t}</font>"
I = lambda t: f"<i>{t}</i>"
z_ = lambda m, i="i": f"<i>z</i><sub><i>{i}</i></sub><sup><i>{m}</i></sup>"


def patient_card(x, y, av, kind="fit", name="", w=76, h=48, sq=12, gap=16, hl=None, ids=None, shared=(), label_size=9):
    """Patient card; the squares show which modalities are observed (filled) or missing (dashed)."""
    cid = new_id()
    vertex(x, y, w, h, "", BLUE if kind == "fit" else ORANGE, cid=cid, arc=14, shadow=True)
    if name:
        text(x, y + 2, w, 14, name, size=label_size, color=MUTED, align="center")
    total = 3 * gap + sq
    x0 = x + (w - total) / 2
    sqs = []
    for q, a in enumerate(av):
        if hl == q:
            pal, d, sw = YELLOW, True, 1.5
        elif a:
            pal, d, sw = (OBS, "#FFFFFF"), False, 1.5
        else:
            pal, d, sw = ("#FFFFFF", "#9A9A9A"), True, 1.5
        if q in shared:
            pal = (pal[0], "#2E7D32")
            sw = 3
        sqs.append(vertex(x0 + q * gap, y + h - sq - 8, sq, sq, "", pal, dashed=d, arc=12, sw=sw))
    return cid, sqs


# ================================================================== canvas and zones
W = 1100
Z1 = vertex(10, 10, 1080, 320, "", ZONE, arc=3, cid="z1")
Z2 = vertex(10, 370, 1080, 450, "", ZONE, arc=3, cid="z2")
Z3 = vertex(10, 860, 1080, 390, "", ZONE, arc=3, cid="z3")
text(30, 16, 700, 28, b("1&nbsp;&nbsp; Fold-wise modality encoding"), size=15, color=INK)
text(30, 376, 900, 28, b("2&nbsp;&nbsp; Availability- and correlation-aware patient graph"), size=15, color=INK)
text(30, 866, 900, 28, b("3&nbsp;&nbsp; Availability-gated graph network, objective and protocol"), size=15, color=INK)
edge(Z1, Z2, exit=(0.5, 1), entry=(0.5, 0), width=2.2)
text(560, 336, 260, 28, small(f"{z_('m')} and {I('a')}<sub>{I('i')}</sub><sup>{I('m')}</sup> for every patient"), size=11)

# ================================================================== row 1: encoding
pills = []
for k, (n, s) in enumerate([("Clinical", "tabular"), ("Genomic / molecular", "tabular"), ("WSI", "slide embedding, 1024-d"), ("CT / MRI", "radiomics, segmentation")]):
    pills.append(vertex(30, 60 + k * 62, 190, 50, f"{n}<br>{small(s)}", GRAY, size=12))
enc = vertex(260, 60, 230, 236,
             b(f"Encoder &#968;<sub>{I('m')}</sub> per modality") + "<br><br>median imputation of missing feature values, with missing indicators<br>standardisation<br>PCA to <i>d<sub>m</sub></i> = 64 when larger<br><br>" +
             small("fitted on fit-set patients with " + f"{I('a')}<sub>{I('i')}</sub><sup>{I('m')}</sup> = 1", WARN), WHITE, dashed=True, size=12)
for k, p in enumerate(pills):
    edge(p, enc, entry=(0, (k * 62 + 25 - 0) / 236))
zbox = vertex(530, 60, 200, 100, b("Embeddings") + f"<br>{z_('m')} &#8712; &#8477;<sup>{I('d')}<sub>{I('m')}</sub></sup><br>" + small(f"set to 0 where {I('a')}<sub>{I('i')}</sub><sup>{I('m')}</sup> = 0"), BLUE, shadow=True)
note = vertex(530, 190, 200, 106, small("A missing <b>feature value</b> inside an observed modality is handled by &#968;<sub><i>m</i></sub>. A missing <b>modality</b> is handled by the graph (row 2).", MUTED),
              WHITE, dashed=True, size=11)
edge(enc, zbox, exit=(1, 0.2), entry=(0, 0.5))

mbox = vertex(770, 56, 305, 262, "", WHITE, arc=5)
text(784, 62, 280, 24, b("Availability matrix") + f" {I('A')} &#8712; {{0,1}}<sup>{I('n')}&#215;{I('M')}</sup>", size=12, color=INK)
grid = [[1, 1, 1, 1], [1, 1, 1, 0], [1, 0, 1, 0], [1, 1, 1, 0], [1, 0, 1, 1], [1, 1, 1, 1], [1, 1, 1, 0]]
gx, gy, cw, ch = 830, 96, 40, 22
for r, row in enumerate(grid):
    text(784, gy + r * ch, 40, ch, I(f"i<sub>{r + 1}</sub>"), size=10, align="right")
    for c, a in enumerate(row):
        vertex(gx + c * cw, gy + r * ch, cw - 3, ch - 3, "", (OBS, "#FFFFFF") if a else ("#FFFFFF", "#B0B0B0"), arc=10, dashed=not a, sw=1)
for c, m in enumerate(["clin", "gen", "wsi", "ct"]):
    text(gx + c * cw, gy + 7 * ch, cw - 3, 14, m, size=10, align="center")
text(784, gy + 7 * ch + 18, 280, 36, small(f"{I('a')}<sub>{I('i')}</sub><sup>{I('m')}</sup> = 1 observed, 0 missing. MMIST-ccRCC: 28% of patients have all four."), size=11)
edge(zbox, mbox, exit=(1, 0.5), entry=(0, 0.25), arrow=True)

# ================================================================== row 2 left: pair-level edge score
PB = vertex(30, 420, 500, 380, "", WHITE, arc=3, cid="pairbox")
text(46, 426, 470, 24, b("Edge score of a patient pair") + f" ({I('i')}, {I('j')})", size=13, color=INK)
for q, m in enumerate(["clin", "gen", "wsi", "ct"]):
    text(60 + 13 + q * 28 - 6, 452, 30, 14, m, size=9, align="center")
ci, sq_i = patient_card(60, 468, [1, 1, 1, 0], "fit", "", w=130, h=62, sq=20, gap=28, shared=(0, 2), label_size=10)
cj, sq_j = patient_card(60, 556, [1, 0, 1, 1], "fit", "", w=130, h=62, sq=20, gap=28, shared=(0, 2), label_size=10)
for q in (0, 2):
    edge(sq_i[q], sq_j[q], color="#2E7D32", width=1.6, arrow=False, ortho=False, dashed=True)
text(36, 492, 22, 22, I("i"), size=13, color=INK, align="center")
text(36, 580, 22, 22, I("j"), size=13, color=INK, align="center")
text(60, 626, 200, 22, f"{I('M')}<sub>{I('ij')}</sub> = {{clin, wsi}}", size=12, color="#2E7D32")

eqs = vertex(240, 452, 280, 196,
             b("Modality-wise similarity") + f"<br>{I('s')}<sub>{I('ij')}</sub><sup>{I('m')}</sup> = cos({z_('m')}, {z_('m', 'j')}), {I('m')} &#8712; {I('M')}<sub>{I('ij')}</sub><br>" +
             b("Label correlation") + f"<br>{I('r')}<sub>{I('m')}</sub> = mean |&#961;({I('z')}<sup>{I('m')}</sup>, {I('y')})|, fit set only<br>" +
             b("Hybrid weight") + f"<br>{I('w')}<sub>{I('m')}</sub> = &#955;/|{I('M')}<sub>{I('ij')}</sub>| + (1&#8722;&#955;) |{I('r')}<sub>{I('m')}</sub>| / &#8721;<sub>{I('m')}'</sub> |{I('r')}<sub>{I('m')}'</sub>|<br>" +
             b("Edge score") + f"<br>{I('e')}<sub>{I('ij')}</sub> = &#8721;<sub>{I('m')}&#8712;{I('M')}<sub>{I('ij')}</sub></sub> {I('w')}<sub>{I('m')}</sub> {I('s')}<sub>{I('ij')}</sub><sup>{I('m')}</sup>",
             GREEN, size=11, shadow=True, align="left", valign="middle", spacing=8)

text(60, 654, 450, 18, small("Contribution of each shared modality (illustrative)"), size=11)
for k, (m, sw_, ww_) in enumerate([("clin", 150, 96), ("wsi", 70, 64)]):
    yy = 678 + k * 50
    text(60, yy, 40, 16, m, size=11, color=INK)
    vertex(104, yy, sw_, 15, "", GREEN, arc=20, sw=1)
    text(104 + sw_ + 6, yy, 70, 15, small(f"{I('s')}<sub>{I('ij')}</sub><sup>{I('m')}</sup>"), size=10)
    vertex(104, yy + 19, ww_, 15, "", YELLOW, arc=20, sw=1)
    text(104 + ww_ + 6, yy + 19, 70, 15, small(f"{I('w')}<sub>{I('m')}</sub>"), size=10)
text(330, 680, 190, 100, small("Weights are renormalised over the shared modalities, so a pair that shares few modalities is still comparable and a shared informative modality counts more."), size=11, valign="top")

# ================================================================== row 2 right: inductive graph and imputation
GB = vertex(590, 420, 480, 380, "", WHITE, arc=3, cid="graphbox")
text(606, 426, 450, 24, b("Inductive top-") + I(b("k")) + b(" graph and imputation"), size=13, color=INK)
edge(PB, GB, exit=(1, 0.5), entry=(0, 0.5), width=2)
text(528, 556, 66, 16, small(f"top-{I('k')}"), size=10, align="center")

P = {
    "a": (620, 470, [1, 1, 1, 1], "fit"), "b": (770, 455, [1, 1, 0, 1], "fit"), "c": (920, 470, [1, 1, 1, 0], "fit"),
    "e": (640, 560, [1, 1, 1, 0], "fit"), "f": (790, 575, [1, 1, 1, 1], "fit"), "g": (940, 565, [1, 0, 1, 1], "fit"),
    "t1": (790, 676, [1, 1, 1, 0], "test"), "t2": (935, 668, [1, 1, 0, 1], "test"),
}
ids = {k: new_id() for k in P}
for a_, b_ in [("a", "b"), ("b", "c"), ("a", "e"), ("b", "e"), ("b", "f"), ("c", "f"), ("c", "g"), ("e", "f"), ("f", "g")]:
    edge(ids[a_], ids[b_], color="#BDBDBD", width=2.2, arrow=False, ortho=False)
for a_, b_ in [("f", "t1"), ("g", "t1"), ("g", "t2"), ("f", "t2")]:
    edge(ids[a_], ids[b_], color="#D79B00", width=2.2, arrow=True, ortho=False)
e_sq = None
for k, (x, y, av, kind) in P.items():
    cid = ids[k]
    vertex(x, y, 76, 48, "", BLUE if kind == "fit" else ORANGE, cid=cid, arc=14, shadow=True)
    text(x, y + 2, 76, 14, f"patient {I(k)}" if kind == "fit" else f"new {I(k)}", size=9, align="center")
    total = 3 * 16 + 12
    x0 = x + (76 - total) / 2
    for q, a in enumerate(av):
        hl = (k == "e" and q == 3)
        pal = YELLOW if hl else ((OBS, "#FFFFFF") if a else ("#FFFFFF", "#9A9A9A"))
        s_id = vertex(x0 + q * 16, y + 48 - 12 - 8, 12, 12, "", pal, dashed=(not a) or hl, arc=12)
        if hl:
            e_sq = s_id
call = vertex(606, 676, 170, 56, b("Missing CT of patient e") + "<br>" + small("mean of the CT of the most similar fit patients"), YELLOW, size=11, shadow=True)
edge(call, e_sq, color="#D6B656", dashed=True, ortho=False)
imp = vertex(606, 744, 450, 48, f"{z_('m').replace('<i>z</i>', '<i>z&#770;</i>')} = &#8721;<sub>{I('j')}&#8712;{I('N')}<sub>{I('k')}</sub><sup>{I('m')}</sup>({I('i')})</sub> {I('e&#771;')}<sub>{I('ij')}</sub> {z_('m', 'j')} / &#8721;<sub>{I('j')}</sub> {I('e&#771;')}<sub>{I('ij')}</sub>" +
             "<br>" + small(f"{I('N')}<sub>{I('k')}</sub><sup>{I('m')}</sup>(i): top-{I('k')} fit patients that observe {I('m')}, ranked by {I('e')}<sub>{I('ij')}</sub>; {I('a')}<sub>{I('i')}</sub><sup>{I('m')}</sup> stays 0"),
             GREEN, size=12)

# ================================================================== row 3: network
tok = vertex(30, 925, 100, 112, b("Inputs") + "<br>" + small(f"{z_('m').replace('<i>z</i>', '<i>z&#770;</i>')}, {I('a')}<sub>{I('i')}</sub>") + "<br>" + small("imputed where missing"), BLUE, size=12, shadow=True)
phi = vertex(160, 925, 110, 112, f"<i>&#981;</i><sub>{I('m')}</sub>" + "<br>" + small("Linear, ReLU, dropout"), WHITE, size=12)
gate = vertex(300, 925, 170, 112, b("Availability gate") + f"<br>{I('g')}<sub>{I('i')}</sub><sup>{I('m')}</sup> = {I('a')}<sub>{I('i')}</sub><sup>{I('m')}</sup> + (1&#8722;{I('a')}<sub>{I('i')}</sub><sup>{I('m')}</sup>) &#963;(&#945;<sub>{I('m')}</sub>)<br>" +
              small("observed 1, imputed learned, missing 0"), YELLOW, size=11, shadow=True)
fuse = vertex(500, 925, 130, 112, b("Fuse") + f"<br>concatenate {I('g')}&#966;(&#183;), Linear, ReLU<br>" + small(f"&#8594; {I('h')}<sub>{I('i')}</sub>"), BLUE, size=11, shadow=True)
gcn = vertex(660, 925, 150, 112, b("2-layer GCN") + f"<br>on {I('A')} + {I('I')}, symmetric norm.<br>" + small(f"&#8594; {I('u')}<sub>{I('i')}</sub>"), GREEN, size=11, shadow=True)
head = vertex(840, 925, 130, 112, b("Head") + f"<br>[{I('h')}<sub>{I('i')}</sub> &#8214; {I('u')}<sub>{I('i')}</sub> &#8214; {I('a')}<sub>{I('i')}</sub>]<br>Linear, &#963;", WHITE, size=11)
out = vertex(1000, 945, 80, 72, b(f"{I('y&#770;')}<sub>{I('i')}</sub>") + "<br>" + small("binary or 8-label"), ORANGE, size=12, shadow=True)
for a_, b_ in [(tok, phi), (phi, gate), (gate, fuse), (fuse, gcn), (gcn, head), (head, out)]:
    edge(a_, b_)
edge(fuse, head, exit=(0.5, 1), entry=(0.5, 1), color="#9A9A9A", dashed=True)
text(620, 1062, 130, 16, small("skip connection"), size=10, align="center")
edge(GB, tok, exit=(0.12, 1), entry=(0, 0.5), width=2, pts=[(648, 846), (19, 846), (19, 981)])
edge(GB, gcn, exit=(0.75, 1), entry=(0.5, 0), width=2)
text(120, 826, 240, 16, small("imputed embeddings and mask"), size=10)
text(780, 826, 200, 18, small("weighted adjacency"), size=10)

prot = vertex(30, 1100, 340, 136, "", WHITE, dashed=True, arc=6)
text(42, 1104, 320, 20, b("Patient-level protocol"), size=12, color=INK)
for k in range(5):
    vertex(42 + k * 63, 1128, 60, 16, "test" if k == 2 else "train", ORANGE if k == 2 else BLUE, size=9, arc=10, sw=1)
vertex(42, 1148, 252, 14, "fit 80%", BLUE, size=9, arc=10, sw=1)
vertex(297, 1148, 63, 14, "val", GREEN, size=9, arc=10, sw=1)
text(42, 1166, 320, 66, small("Stratified 5-fold split by patient ID, 3 seeds. Encoders, " + f"{I('r')}<sub>{I('m')}</sub>" + ", neighbour pool and resampling are fitted on the fit set only. The test fold keeps its original class distribution."), size=10, valign="top")

opt = vertex(390, 1100, 310, 136, b("Optimisation") + "<br>" + small("Adam, learning rate 10<sup>&#8722;3</sup>, weight decay 10<sup>&#8722;3</sup><br>hidden size 32, dropout 0.5<br>full batch, at most 500 epochs<br>early stopping on validation loss, patience 50"),
            WHITE, dashed=True, size=12, arc=6)
loss = vertex(720, 1100, 360, 136, b("Imbalance-aware objective") + f"<br>{I('L')} = &#8722;(1/|&#119979;|) &#8721;<sub>{I('i')}</sub>&#8721;<sub>{I('l')}</sub> [&#946;<sub>{I('l')}</sub> {I('y')}<sub>{I('il')}</sub> log {I('y&#770;')}<sub>{I('il')}</sub> + (1&#8722;{I('y')}<sub>{I('il')}</sub>) log(1&#8722;{I('y&#770;')}<sub>{I('il')}</sub>)]<br>&#946;<sub>{I('l')}</sub> = {I('n')}<sub>{I('l')}</sub><sup>&#8722;</sup>/{I('n')}<sub>{I('l')}</sub><sup>+</sup><br>" +
              small("alternatives: over/undersampling, SMOTE (graph rebuilt), focal loss, threshold tuning on validation"), GREEN, size=11, shadow=True, arc=6)
edge(out, loss, exit=(0.5, 1), entry=(0.84, 0), dashed=True)

xml = ('<mxfile host="Electron" type="device"><diagram id="mesgraph3" name="MES-Graph framework v3">'
       '<mxGraphModel dx="1100" dy="1260" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" '
       'pageScale="1" pageWidth="1100" pageHeight="1260" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
       + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
OUT.write_text(xml)
print("wrote", OUT, len(cells), "cells")
