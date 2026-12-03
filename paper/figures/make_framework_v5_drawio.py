"""Generate paper/figures/framework_v5.drawio (English) and framework_v5_id.drawio (Indonesian).

Flowchart style that follows the author's own diagram (datmin-method-MMIST-ccRCC IO): rounded pastel boxes,
Raleway font, orthogonal arrows, left-to-right flow. The content is the main method of the paper:
availability-aware patient graph + class-weighted XGBoost base model + GCN correction (G7).

Run:    python paper/figures/make_framework_v5_drawio.py
Export: draw.io -x -f pdf --crop -b 6 -o paper/figures/framework_v5.pdf paper/figures/framework_v5.drawio
"""

from pathlib import Path
from xml.sax.saxutils import quoteattr

HERE = Path(__file__).resolve().parent
FONT = "fontFamily=Raleway;fontSource=https://fonts.googleapis.com/css?family=Raleway;"
GREEN, BLUE, YELLOW, ORANGE, GREY = "#d5e8d4", "#dae8fc", "#fff2cc", "#ffe6cc", "#f5f5f5"

T = {
    "en": {
        "hdr": "Each patient<br><span style='font-family:monospace;font-size:9px'>case_id</span>",
        "in": ["Clinical<br>(tabular)", "Genomic / molecular<br>markers", "Imaging features<br>(WSI, MRI, CT)", "Fundus embeddings<br>(ResNet-50, 2048-d)"],
        "pre": "<b>Per-modality encoder &psi;<sub>m</sub></b><br><br>median imputation<br>+ standardisation<br>+ PCA (up to 64-d)<br><br>fitted on the fit set only,<br>on patients who have the modality",
        "feat": "<b>Per-patient features</b><br><br>Z<sub>i</sub> = { z<sub>i</sub><sup>1</sup>, &hellip;, z<sub>i</sub><sup>M</sup> }<br>a<sub>i</sub> = availability mask<br>a<sub>i</sub><sup>m</sup> = 1 if modality m is observed<br>missing modality: z = 0, masked",
        "mes": "<b style='font-size:13px'>Availability-aware similarity (MES)</b><br><br>only modalities shared by BOTH patients<br><b>e<sub>ij</sub> = &Sigma;<sub>m &isin; M<sub>ij</sub></sub> w<sub>m</sub> &middot; cos(z<sub>i</sub><sup>m</sup>, z<sub>j</sub><sup>m</sup>)</b><br>w<sub>m</sub> = &lambda;/|M<sub>ij</sub>| + (1 &minus; &lambda;) |r<sub>m</sub>| / &Sigma;|r<sub>m&prime;</sub>|<br>r<sub>m</sub> = label correlation on the fit pool<br>no shared modality: no edge",
        "topk": "<b>Top-k sparsification</b><br><br>k = 10, neighbours from the<br>fit pool only (inductive)",
        "graph": "<b>Patient graph A</b><br><br>nodes = patients<br>edge weight = e<sub>ij</sub><br>test patients receive edges<br>from fit patients only",
        "proj": "<b>Linear projection</b><br>of [ z<sub>i</sub> &#8214; a<sub>i</sub> ]<br>(missing modality masked)",
        "gcn": "<b>Graph correction (GCN &times; 2)</b><br><br>u<sub>i</sub> = GCN(projection, A)<br><b>&delta;<sub>i</sub> = w<sup>&#8868;</sup>u<sub>i</sub> + b</b>",
        "xgb": "<b>Class-weighted XGBoost</b><br><br>on [ z<sub>i</sub> &#8214; a<sub>i</sub> ]<br>base logit &ell;<sub>i</sub>: out-of-fold,<br>5-fold on the fit pool",
        "sum": "<b>&ycirc;<sub>i</sub> = &sigma;( &ell;<sub>i</sub> + &delta;<sub>i</sub> )</b><br><br>the graph can only add<br>a correction to &ell;<sub>i</sub>",
        "out": "Prediction per patient<br>12-month survival / normal vs abnormal",
        "loss": "Loss: class-weighted BCE,<br>&beta; = n<sup>&minus;</sup> / n<sup>+</sup>",
        "opt": "<b>Optional variants</b> (not in the main configuration)",
        "opt1": "<b>Graph imputation</b><br>missing z<sub>i</sub><sup>m</sup> = weighted mean over<br>neighbours that observe m",
        "opt2": "<b>Availability-gated GCN (F8)</b><br>g<sub>i</sub><sup>m</sup> = a<sub>i</sub><sup>m</sup> + (1 &minus; a<sub>i</sub><sup>m</sup>) &sigma;(&alpha;<sub>m</sub>)",
    },
    "id": {
        "hdr": "Setiap pasien<br><span style='font-family:monospace;font-size:9px'>case_id</span>",
        "in": ["Klinis<br>(tabular)", "Genomik / penanda<br>molekuler", "Fitur pencitraan<br>(WSI, MRI, CT)", "Embedding fundus<br>(ResNet-50, 2048-d)"],
        "pre": "<b>Encoder per modalitas &psi;<sub>m</sub></b><br><br>imputasi median<br>+ standardisasi<br>+ PCA (hingga 64-d)<br><br>di-fit hanya pada fit set,<br>pada pasien yang memiliki modalitas",
        "feat": "<b>Fitur per pasien</b><br><br>Z<sub>i</sub> = { z<sub>i</sub><sup>1</sup>, &hellip;, z<sub>i</sub><sup>M</sup> }<br>a<sub>i</sub> = mask ketersediaan<br>a<sub>i</sub><sup>m</sup> = 1 jika modalitas m teramati<br>modalitas hilang: z = 0, di-mask",
        "mes": "<b style='font-size:13px'>Kemiripan sadar ketersediaan (MES)</b><br><br>hanya modalitas yang dimiliki KEDUA pasien<br><b>e<sub>ij</sub> = &Sigma;<sub>m &isin; M<sub>ij</sub></sub> w<sub>m</sub> &middot; cos(z<sub>i</sub><sup>m</sup>, z<sub>j</sub><sup>m</sup>)</b><br>w<sub>m</sub> = &lambda;/|M<sub>ij</sub>| + (1 &minus; &lambda;) |r<sub>m</sub>| / &Sigma;|r<sub>m&prime;</sub>|<br>r<sub>m</sub> = korelasi dengan label pada fit pool<br>tidak ada modalitas bersama: tidak ada edge",
        "topk": "<b>Sparsifikasi top-k</b><br><br>k = 10, tetangga hanya dari<br>fit pool (induktif)",
        "graph": "<b>Graph pasien A</b><br><br>node = pasien<br>bobot edge = e<sub>ij</sub><br>pasien uji menerima edge<br>hanya dari pasien fit",
        "proj": "<b>Proyeksi linear</b><br>dari [ z<sub>i</sub> &#8214; a<sub>i</sub> ]<br>(modalitas hilang di-mask)",
        "gcn": "<b>Koreksi graph (GCN &times; 2)</b><br><br>u<sub>i</sub> = GCN(proyeksi, A)<br><b>&delta;<sub>i</sub> = w<sup>&#8868;</sup>u<sub>i</sub> + b</b>",
        "xgb": "<b>XGBoost berbobot kelas</b><br><br>pada [ z<sub>i</sub> &#8214; a<sub>i</sub> ]<br>logit dasar &ell;<sub>i</sub>: out-of-fold,<br>5-fold pada fit pool",
        "sum": "<b>&ycirc;<sub>i</sub> = &sigma;( &ell;<sub>i</sub> + &delta;<sub>i</sub> )</b><br><br>graph hanya dapat menambahkan<br>koreksi pada &ell;<sub>i</sub>",
        "out": "Prediksi per pasien<br>survival 12 bulan / normal vs abnormal",
        "loss": "Loss: BCE berbobot kelas,<br>&beta; = n<sup>&minus;</sup> / n<sup>+</sup>",
        "opt": "<b>Varian opsional</b> (tidak ada pada konfigurasi utama)",
        "opt1": "<b>Imputasi graph</b><br>z<sub>i</sub><sup>m</sup> yang hilang = rata-rata berbobot<br>tetangga yang mengamati m",
        "opt2": "<b>GCN dengan availability gate (F8)</b><br>g<sub>i</sub><sup>m</sup> = a<sub>i</sub><sup>m</sup> + (1 &minus; a<sub>i</sub><sup>m</sup>) &sigma;(&alpha;<sub>m</sub>)",
    },
}


def build(lang):
    t = T[lang]
    cells, ids = [], {}
    n = [1]

    def box(key, x, y, w, h, html, fill="#ffffff", stroke="none", dashed=False, size=11, arc=15, bold=False, color="#333333"):
        n[0] += 1
        i = f"b{n[0]}"
        ids[key] = i
        st = (f"rounded=1;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};fontColor={color};arcSize={arc};"
              f"fontSize={size};{FONT}" + ("dashed=1;" if dashed else "") + ("fontStyle=1;" if bold else ""))
        cells.append(f'<mxCell id="{i}" value={quoteattr(html)} style="{st}" vertex="1" parent="1">'
                     f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')

    def label(x, y, w, h, html, size=11, color="#666666", align="center"):
        n[0] += 1
        cells.append(f'<mxCell id="t{n[0]}" value={quoteattr(html)} style="text;html=1;whiteSpace=wrap;align={align};verticalAlign=middle;'
                     f'fontSize={size};fontColor={color};{FONT}" vertex="1" parent="1">'
                     f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')

    def edge(a, b, ex=(1, 0.5), en=(0, 0.5), pts=(), dashed=False):
        n[0] += 1
        st = (f"edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX={ex[0]};exitY={ex[1]};exitDx=0;exitDy=0;"
              f"entryX={en[0]};entryY={en[1]};entryDx=0;entryDy=0;" + ("dashed=1;" if dashed else ""))
        geo = '<mxGeometry relative="1" as="geometry">'
        if pts:
            geo += '<Array as="points">' + "".join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in pts) + "</Array>"
        geo += "</mxGeometry>"
        cells.append(f'<mxCell id="e{n[0]}" style="{st}" edge="1" parent="1" source="{ids[a]}" target="{ids[b]}">{geo}</mxCell>')

    # --- inputs
    box("hdr", 20, 10, 150, 50, t["hdr"], ORANGE, "#d79b00", size=12, bold=True)
    for k, y in enumerate([90, 155, 220, 285]):
        box(f"in{k}", 20, y, 150, 52, t["in"][k], GREY, size=11, bold=True)
    box("pre", 215, 90, 160, 247, t["pre"], "#ffffff", "#b3b3b3", dashed=True, size=11, arc=8)
    for k in range(4):
        edge(f"in{k}", "pre", pts=[(193, 116 + 65 * k), (193, 213)] if k not in (1, 2) else [(193, 181 + 65 * (k - 1)), (193, 213)])
    box("feat", 420, 150, 215, 150, t["feat"], BLUE, size=11)
    edge("pre", "feat")
    # --- graph row
    box("mes", 690, 20, 340, 165, t["mes"], GREEN, size=11)
    box("topk", 1075, 62, 180, 80, t["topk"], "#ffffff", "#c9c9c9", size=11)
    box("graph", 1300, 42, 190, 115, t["graph"], GREY, "#d0d0d0", size=11)
    edge("feat", "mes", pts=[(662, 225), (662, 102)])
    edge("mes", "topk")
    edge("topk", "graph")
    # --- correction row
    box("proj", 690, 235, 250, 80, t["proj"], "#ffffff", "#c9c9c9", size=11)
    box("gcn", 1300, 215, 190, 120, t["gcn"], GREEN, size=11)
    edge("feat", "proj", pts=[(662, 225), (662, 275)])
    edge("graph", "gcn", ex=(0.5, 1), en=(0.5, 0))
    edge("proj", "gcn")
    # --- base model row
    box("xgb", 690, 390, 340, 100, t["xgb"], YELLOW, size=11)
    edge("feat", "xgb", ex=(0.5, 1), en=(0, 0.5), pts=[(527, 440)])
    # --- output
    box("sum", 1545, 230, 170, 90, t["sum"], "#ffffff", "#666666", size=11)
    box("out", 1545, 110, 170, 70, t["out"], ORANGE, "#d79b00", size=11)
    edge("gcn", "sum")
    edge("xgb", "sum", en=(0.5, 1), pts=[(1630, 440)])
    edge("sum", "out", ex=(0.5, 0), en=(0.5, 1))
    label(1500, 455, 220, 40, t["loss"], size=11)
    # --- optional variants
    box("optc", 20, 380, 360, 190, "", GREY, "#666666", dashed=True, arc=6)
    label(30, 386, 340, 24, t["opt"], size=11, color="#333333")
    box("opt1", 40, 420, 320, 62, t["opt1"], "#ffffff", "#c9c9c9", size=10)
    box("opt2", 40, 494, 320, 58, t["opt2"], "#ffffff", "#c9c9c9", size=10)

    name = "MES-Graph framework v5" + (" (id)" if lang == "id" else "")
    return ('<mxfile host="app.diagrams.net"><diagram id="mesgraph5" name="%s"><mxGraphModel dx="1700" dy="900" grid="1" gridSize="10" guides="1" '
            'tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="1760" pageHeight="600" math="0" shadow="0"><root>'
            '<mxCell id="0"/><mxCell id="1" parent="0"/>%s</root></mxGraphModel></diagram></mxfile>') % (name, "".join(cells))


for lang, fn in [("en", "framework_v5.drawio"), ("id", "framework_v5_id.drawio")]:
    (HERE / fn).write_text(build(lang))
    print("wrote", fn)
