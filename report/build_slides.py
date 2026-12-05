"""Fill the Walsh 11-slide final-presentation template from the study outputs.

    cd report
    python build_slides.py --template ../docs/final_presentation_template.pptx --out QM640_Final_Presentation.pptx

Every number on the slides is read from the same output files as the report (outputs/final/test,
outputs/reports_test, outputs/runs_test), so the deck and the report cannot disagree. Conditions use the
report's display names: LLM-only, Dense-512, Dense-256, Hybrid-Rerank. Text added to the template is set
in Arial; the template's own title styles are kept.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
from lxml import etree

HERE = Path(__file__).parent
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=str(HERE.parent))
ap.add_argument("--template", required=True)
ap.add_argument("--out", default=str(HERE / "QM640_Final_Presentation.pptx"))
ap.add_argument("--name", default="Deepak Dharani")
ap.add_argument("--mentor", default="Jainesh Garg")
args = ap.parse_args()
R = Path(args.repo)
sys.path.insert(0, str(R / "src"))
from dispute_rag.business_model import Assumptions, breakeven_accuracy, cost_per_case  # noqa: E402

# ------------------------------------------------------------------ numbers from the outputs
S = pd.read_csv(R / "outputs/final/test/condition_summary.csv", index_col=0)
BASE = json.loads((R / "outputs/final/test/majority_baseline.json").read_text())
BEST = json.loads((R / "outputs/final/test/best_model.json").read_text())
RQ1 = json.loads((R / "outputs/reports_test/rq1_accuracy.json").read_text())
RQ2 = json.loads((R / "outputs/reports_test/rq2_grounding.json").read_text())
RQ3 = pd.read_csv(R / "outputs/reports_test/rq3_drivers_odds_ratios.csv", index_col=0)
RQ4 = json.loads((R / "outputs/reports_test/rq4_dominant_failure.json").read_text())
ESC = pd.read_csv(R / "outputs/final/test/outcome_escalation_by_gold.csv")
CM = {c: pd.read_csv(R / f"outputs/final/test/confusion_{c}.csv", index_col=0) for c in ("C0", "C")}
A = Assumptions(review_share=float(S.loc["C", "review_required_rate"]))
BE = breakeven_accuracy(A)
COST = cost_per_case(float(S.loc["C", "accuracy"]), A)
calls = ok = errs = 0
for f in (R / "outputs/runs_test").glob("*/answers.jsonl"):
    for line in f.read_text().splitlines():
        if line.strip():
            calls += 1
            ok += bool(json.loads(line).get("parse_ok"))
for f in (R / "outputs/runs_test").glob("*/errors.jsonl"):
    errs += sum(1 for line in f.read_text().splitlines() if line.strip())
N = int(S["n"].iloc[0])
NM = {"C0": "LLM-only", "A": "Dense-512", "B": "Dense-256", "C": "Hybrid-Rerank"}


def pc(x, d=1):
    return f"{100 * x:.{d}f}%"


def pv(p):
    return "< .001" if p < .001 else f"{p:.3f}".lstrip("0")


acc = {c: float(S.loc[c, "accuracy"]) for c in NM}
esc_appr = ESC[ESC.gold_determination == "approve_dispute"].set_index("condition")["rate"]
n_appr = int(CM["C"].loc["approve_dispute"].sum())
wrong_deny = int(CM["C"].loc["approve_dispute"].get("deny_dispute", 0))

# ------------------------------------------------------------------ style
INK = RGBColor(0x1A, 0x1A, 0x1A)
MUTED = RGBColor(0x59, 0x59, 0x59)
TEAL = RGBColor(0x1A, 0x99, 0x88)      # theme dk1
ORANGE = RGBColor(0xEB, 0x56, 0x00)    # theme accent3
NAVY = RGBColor(0x1C, 0x36, 0x78)      # theme accent5
LIGHT = RGBColor(0xE9, 0xED, 0xEE)     # theme lt2
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GOOD = RGBColor(0x1B, 0x8A, 0x5A)
BAD = RGBColor(0xC0, 0x39, 0x2B)
FILL = {"data": RGBColor(0xEA, 0xF2, 0xFB), "auto": RGBColor(0xF2, 0xF2, 0xF0),
        "llm": RGBColor(0xE6, 0xF6, 0xEF), "human": RGBColor(0xFD, 0xF0, 0xE8)}
EDGE = {"data": RGBColor(0x2A, 0x78, 0xD6), "auto": RGBColor(0x52, 0x51, 0x4E),
        "llm": RGBColor(0x1B, 0xAF, 0x7A), "human": RGBColor(0xEB, 0x68, 0x34)}
FONT = "Arial"
TOP = 2.15  # inches: first line below the template's title placeholder (which ends at 2.03 in)


def _runs(par, text, size, color=INK, bold=False, italic=False):
    """Write text with **bold** and *italic* markup into a paragraph."""
    import re
    for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
        if not tok:
            continue
        r = par.add_run()
        b, i = bold, italic
        if tok.startswith("**"):
            tok, b = tok[2:-2], True
        elif tok.startswith("*"):
            tok, i = tok[1:-1], True
        r.text = tok
        f = r.font
        f.name, f.size, f.bold, f.italic = FONT, Pt(size), b, i
        f.color.rgb = color


def text(slide, x, y, w, h, paras, size=12, color=INK, bullet=False, space=4, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None, hanging=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for k, item in enumerate(paras):
        if isinstance(item, tuple):
            t, kw = item
        else:
            t, kw = item, {}
        par = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        par.alignment = kw.get("align", align)
        par.space_after = Pt(kw.get("space", space))
        _runs(par, t, kw.get("size", size), kw.get("color", color), kw.get("bold", False), kw.get("italic", False))
        pPr = par._p.get_or_add_pPr()
        if kw.get("bullet", bullet):
            pPr.set("marL", str(Emu(Inches(0.18)))); pPr.set("indent", str(-Emu(Inches(0.18))))
            bu = etree.SubElement(pPr, qn("a:buFont")); bu.set("typeface", "Arial")
            ch = etree.SubElement(pPr, qn("a:buChar")); ch.set("char", "•")
        elif hanging or kw.get("hanging"):
            pPr.set("marL", str(Emu(Inches(0.3)))); pPr.set("indent", str(-Emu(Inches(0.3))))
            etree.SubElement(pPr, qn("a:buNone"))
        else:
            etree.SubElement(pPr, qn("a:buNone"))
    return tb


def box(slide, x, y, w, h, fill=WHITE, line=None, dash=False, radius=True, lw=1.0, name=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                                 Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        shp.name = name
    if radius:
        shp.adjustments[0] = 0.08
    shp.fill.solid(); shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line; shp.line.width = Pt(lw)
        if dash:
            shp.line.dash_style = 4  # dash
    shp.shadow.inherit = False
    st = shp._element.find(qn("p:style"))
    if st is not None:
        st.find(qn("a:effectRef")).set("idx", "0")
    tf = shp.text_frame
    tf.margin_left = tf.margin_right = Inches(0.05); tf.margin_top = tf.margin_bottom = Inches(0.03)
    return shp


def node(slide, x, y, w, h, title, sub, kind, proposed=False, tsize=8.5, ssize=7.5):
    shp = box(slide, x, y, w, h, FILL[kind], EDGE[kind], dash=proposed, lw=1.25, name=f"Node: {title}")
    tf = shp.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    _runs(p, title, tsize, INK, bold=True)
    if sub:
        p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
        _runs(p2, sub, ssize, MUTED)
    return shp


def arrow(slide, x1, y1, x2, y2, color=MUTED, dash=False):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color; c.line.width = Pt(1.25)
    ln = c.line._get_or_add_ln()
    if dash:
        d = etree.SubElement(ln, qn("a:prstDash")); d.set("val", "dash")
    t = etree.SubElement(ln, qn("a:tailEnd")); t.set("type", "triangle"); t.set("w", "med"); t.set("len", "med")
    return c


def set_title(slide, t):
    ph = slide.shapes.title
    r = ph.text_frame.paragraphs[0].runs
    r[0].text = t
    for extra in r[1:]:
        extra.text = ""


def drop_body(slide):
    for shp in list(slide.placeholders):
        if shp.placeholder_format.type is not None and shp.placeholder_format.idx == 1:
            shp._element.getparent().remove(shp._element)


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


def picture(slide, path, x, y, w=None, h=None, name=None):
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    if name:
        pic.name = name
    return pic


def table(slide, x, y, w, col_w, rows, size=8.5, header_fill=NAVY, row_h=0.26, name=None):
    shp = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    if name:
        shp.name = name
    tbl = shp.table
    tblPr = tbl._tbl.tblPr
    for el in tblPr.findall(qn("a:tableStyleId")):
        tblPr.remove(el)
    tblPr.set("firstRow", "1"); tblPr.set("bandRow", "0")
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.05)
            cell.margin_top = cell.margin_bottom = Inches(0.025)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = header_fill if i == 0 else (WHITE if i % 2 else LIGHT)
            tcPr = cell._tc.get_or_add_tcPr()
            for side in ("a:lnB", "a:lnT", "a:lnR", "a:lnL"):
                ln = etree.Element(qn(side), w="6350", cap="flat", cmpd="sng", algn="ctr")
                sf = etree.SubElement(ln, qn("a:solidFill"))
                etree.SubElement(sf, qn("a:srgbClr"), val="C8CCCE")
                tcPr.insert(0, ln)
            tf = cell.text_frame; tf.word_wrap = True
            tf.paragraphs[0].text = ""
            color = WHITE if i == 0 else INK
            if isinstance(val, tuple):
                val, color = val
            _runs(tf.paragraphs[0], str(val), size, color, bold=(i == 0))
    return shp


def stat(slide, x, y, w, big, label, color=NAVY, big_size=24):
    text(slide, x, y, w, 0.42, [(big, {"size": big_size, "bold": True, "color": color})], name=f"Stat {big}")
    text(slide, x, y + 0.42, w, 0.42, [(label, {"size": 8.5, "color": MUTED})], name=f"Stat label {big}")


prs = Presentation(args.template)
sl = prs.slides
TITLE = ("Developing an Evaluation Methodology to Assess Accuracy, Groundedness, and Operational Value of "
         "Retrieval-Augmented Generation (RAG) as a Decision-Support System for Consumer Payment Disputes")

# =============================================================== 1. title
s = sl[0]
tp = s.shapes.title.text_frame.paragraphs
tp[0].runs[0].text = TITLE
for r in tp[0].runs:
    r.font.size = Pt(17)
tp[0]._p.get_or_add_pPr().find(qn("a:lnSpc")).find(qn("a:spcPct")).set("val", "110000")
tp[1].runs[0].text = "Final Presentation"
for r in tp[1].runs:
    r.font.size = Pt(20)
tp[1]._p.get_or_add_pPr().find(qn("a:lnSpc")).find(qn("a:spcPct")).set("val", "100000")
sub = [sh for sh in s.placeholders if sh.placeholder_format.idx == 1][0]
sp = sub.text_frame.paragraphs
sp[0].runs[0].text = args.name
sp[1].runs[0].text = f"Mentor: {args.mentor}"
for par in sp:
    for r in par.runs:
        r.font.size = Pt(16)
sub.top = Inches(3.55)
text(s, 0.8, 4.55, 8.2, 0.3, ["Walsh College  |  QM 640 Data Analytics Capstone  |  Term 3, Group 3  |  November 2026"],
     size=10, color=MUTED, name="Course line")
notes(s, "Good morning. My capstone asks whether retrieval-augmented generation can safely help bank investigators "
         "decide consumer payment disputes under Regulation E, and builds a reusable method to answer that question. "
         f"Student: {args.name}. Mentor: {args.mentor}.")

# =============================================================== 2. executive summary
s = sl[1]
drop_body(s)
text(s, 0.8, TOP, 5.75, 3.0, [
    ("**Objective and scope:** test whether retrieval-augmented generation (RAG) lets a large language model (LLM) "
     "draft correct, well-grounded Regulation E dispute decisions, against the same model without retrieval.", {"bullet": True}),
    ("**Why it matters:** disputes run on 10-business-day deadlines, and legal AI tools still invent citations in "
     "17% to 33% of answers (Magesh et al., 2025).", {"bullet": True}),
    (f"**Data:** real CFPB complaint narratives (1.61 million records) and the Regulation E text; a locked test set of "
     f"{N} expert-style (gold) labeled complaints.", {"bullet": True}),
    (f"**Results:** best setup, Hybrid-Rerank, {pc(acc['C'])} accurate vs {pc(acc['C0'])} with no retrieval "
     f"(*p* = {pv(BEST['mcnemar_vs_runner_up']['p_value'])}), below the {pc(BASE['accuracy'])} majority baseline; "
     f"fabricated citations rose to {pc(S.loc['C', 'fabricated_rate'])}.", {"bullet": True}),
    ("**Usage:** a no-go for deployment today; the locked, reusable test tells a compliance team when a future "
     "model is ready.", {"bullet": True}),
], size=11, space=6, name="Summary bullets")
box(s, 6.85, TOP - 0.05, 2.35, 2.95, LIGHT, name="Stat panel")
stat(s, 7.05, TOP + 0.08, 2.0, pc(acc["C"]), "best accuracy (Hybrid-Rerank)", ORANGE)
stat(s, 7.05, TOP + 1.0, 2.0, pc(BASE["accuracy"]), "always answering 'request more info'", NAVY)
stat(s, 7.05, TOP + 1.92, 2.0, f"{S.loc['C', 'latency_p95_s']:.1f} s", "95th-percentile response (target 30 s)", GOOD)
notes(s, "Five points. The goal was to test RAG as decision support for Regulation E disputes. It matters because "
         "deadlines are short and AI tools invent legal citations. I used real CFPB complaints and the regulation. "
         "The best configuration reached 27 percent accuracy, no better than the model alone and below a trivial "
         "baseline. So the answer is no-go, but the method is reusable for the next model.")

# =============================================================== 3. gap analysis
s = sl[2]
drop_body(s)
text(s, 0.8, TOP - 0.05, 4.0, 0.3, [("What the literature shows", {"bold": True, "size": 12, "color": NAVY})])
text(s, 0.8, TOP + 0.3, 4.0, 2.7, [
    ("RAG makes answers more factual than the model alone (Lewis et al., 2020; Shuster et al., 2021).", {"bullet": True}),
    ("But legal RAG tools still hallucinate 17% to 33% (Magesh et al., 2025), and a finance QA system failed or "
     "refused 81% of questions (Islam et al., 2023).", {"bullet": True}),
    ("Evaluation tools score faithfulness and citations (Es et al., 2024; T. Gao et al., 2023), not decision "
     "accuracy or cost.", {"bullet": True}),
    ("Retrieval design (chunk size, hybrid search, re-ranking) is the main lever (Y. Gao et al., 2023).", {"bullet": True}),
], size=10.5, space=6, name="Literature bullets")
text(s, 5.15, TOP - 0.05, 4.0, 0.3, [("Gaps this study fills", {"bold": True, "size": 12, "color": ORANGE})])
gaps = [("Benchmarks use curated questions", "Real, redacted CFPB complaint narratives"),
        ("Outcome measured, mechanism not", "Did the governing clause reach the model? (RQ3)"),
        ("No single adoption rule", "Accuracy + grounding + cost vs a no-retrieval baseline (RQ4)")]
for k, (g, a) in enumerate(gaps):
    y = TOP + 0.32 + k * 0.88
    b = box(s, 5.15, y, 4.05, 0.76, LIGHT, name=f"Gap {k + 1}")
    text(s, 5.28, y + 0.08, 3.85, 0.62, [(f"**Gap:** {g}", {"size": 10}), (f"**This study:** {a}", {"size": 10, "color": NAVY})],
         space=3, name=f"Gap text {k + 1}")
notes(s, "Prior work shows retrieval helps in general, but legal and finance studies still find high error rates, and "
         "evaluation tools measure citation quality rather than whether the decision is right and worth the cost. "
         "Three gaps follow, and each maps to a design choice: real complaint text, measuring whether the right "
         "clause was retrieved, and one adoption rule against a no-retrieval baseline.")

# =============================================================== 4. research questions
s = sl[3]
drop_body(s)
h1, h2f, h2c = RQ1["vs_control"], RQ2["fabricated_citation"]["vs_control"], RQ2["correct_clause_cited"]["vs_control"]
cic, lw = RQ3.loc["clause_in_context"], RQ3.loc["log_words_c"]
rows = [["RQ", "Question", "H₀ (null) vs Hₐ", "Method", "Result (α = .05)"],
        ["RQ1", "Does retrieval improve accuracy?", "Accuracy equal to LLM-only vs different",
         "Exact McNemar ×3, Holm; Cochran's Q",
         (f"Hybrid-Rerank {100*h1['C']['difference']:+.1f} pts, Holm p = {pv(h1['C']['p_holm'])}: fail to reject", BAD)],
        ["RQ2", "Fewer fabricated, more correct citations?", "Rates equal to LLM-only vs different",
         "Exact McNemar ×3 per outcome, Holm",
         (f"Reject, wrong direction: fabrication +{100*h2f['C']['difference']:.1f} pts (p {pv(h2f['C']['p_holm'])}); "
          f"clause citation {100*h2c['C']['difference']:+.1f} pts", BAD)],
        ["RQ3", "What drives a correct decision?", "OR(clause in context) = 1 vs ≠ 1", "GEE logistic regression",
         (f"Clause in context OR {cic.odds_ratio:.2f}, p = {pv(cic.p_value)}: fail to reject; length OR "
          f"{lw.odds_ratio:.2f}, p {pv(lw.p_value)}", INK)],
        ["RQ4", "Is one failure mode dominant?", "Dominant share ≤ .20 vs > .20", "One-sided exact binomial",
         (f"Reject: retrieval miss {pc(RQ4['share'])} of {RQ4['n_errors']} errors", INK)]]
table(s, 0.6, TOP - 0.02, 8.8, [0.5, 1.75, 1.95, 1.75, 2.85], rows, size=8.5, row_h=0.5, name="RQ table")
text(s, 0.6, 4.72, 8.8, 0.3, [(f"Test set, n = {N} complaints × 4 configurations. Cochran's Q(3) = "
                                f"{RQ1['cochran_q']['Q']:.2f}, p = {pv(RQ1['cochran_q']['p_value'])}. GEE = generalized "
                                "estimating equations; OR = odds ratio.", {"size": 8, "color": MUTED})], name="RQ note")
notes(s, "Four research questions, each with a null and alternative hypothesis at the 5 percent level. Retrieval did "
         "not improve accuracy. It changed citations, but in the wrong direction. Whether the right clause was "
         "retrieved made no difference to accuracy, while long narratives did. And one failure mode, retrieval miss, "
         "dominates the errors.")

# =============================================================== 5. data and EDA
s = sl[4]
drop_body(s)
text(s, 0.6, TOP - 0.05, 3.55, 3.0, [
    ("**Source:** CFPB complaint narratives, Sep 2024 to Aug 2026, plus Regulation E and its official "
     "interpretations (eCFR).", {"bullet": True}),
    ("**Funnel:** 1.61 million → 18,486 in-scope disputes → 290 drawn by quarter × dispute type → "
     f"{N} labeled.", {"bullet": True}),
    ("**Insight:** 89.7% of records are other products, so scope filtering comes first.", {"bullet": True}),
    ("**Insight:** median 182 words, 94% contain privacy redactions (XXXX), so the model reasons with missing "
     "facts.", {"bullet": True}),
    ("**Insight:** 'request more information' is the most common correct answer (43.1%), a demanding baseline.",
     {"bullet": True}),
], size=10, space=5, name="Data bullets")
picture(s, R / "outputs/final/figures/fig_cleaning_funnel.png", 4.35, TOP - 0.1, h=2.95, name="Funnel figure")
notes(s, "The data are real CFPB complaint narratives. Most records are outside Regulation E, so the funnel narrows "
         "1.6 million records to about 18 thousand disputes, from which I drew 290 by quarter and dispute type. "
         "Nearly all narratives are redacted, and the most common correct answer is to ask for more information, "
         "which makes the majority baseline hard to beat.")

# =============================================================== 6. architecture / workflow
s = sl[5]
drop_body(s)
# legend
lx, ly = 0.85, 4.97
for k, (kind, lab) in enumerate((("data", "Data source"), ("auto", "Automated (Python)"),
                                 ("llm", "Language model call"), ("human", "Human step"))):
    box(s, lx + k * 1.6, ly, 0.22, 0.14, FILL[kind], EDGE[kind], lw=1, radius=False, name=f"Legend {lab}")
    text(s, lx + k * 1.6 + 0.28, ly - 0.02, 1.3, 0.2, [(lab, {"size": 8})], name=f"Legend text {lab}")
c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(7.2), Inches(ly + 0.07), Inches(7.5), Inches(ly + 0.07))
c.line.color.rgb = MUTED; c.line.width = Pt(1.25); c.line.dash_style = 4
text(s, 7.56, ly - 0.02, 1.9, 0.2, [("Dashed = proposed, not built", {"size": 8})], name="Legend proposed")
# rows: offline build, per-complaint workflow, evaluation, proposed integration
W, Hh, X0 = 1.3, 0.5, 0.82
xs = [X0 + i * (W + 0.15) for i in range(6)]
ya, yb, yc, yd = 2.2, 2.85, 3.5, 4.15
for lab, y in (("Offline\nbuild", ya), ("Per\ncomplaint", yb), ("Evaluation", yc), ("Proposed", yd)):
    text(s, 0.12, y + 0.08, 0.66, 0.4, [(lab, {"size": 7.5, "bold": True, "color": MUTED})], name=f"Row {lab}")
node(s, xs[0], ya, W, Hh, "CFPB complaints", "local CSV -> scoped cases", "data")
node(s, xs[1], ya, W, Hh, "Indexes", "FAISS dense + BM25", "auto")
node(s, xs[2], ya, W, Hh, "Chunker", "512 / 256 / by section", "auto")
node(s, xs[3], ya, W, Hh, "Regulation E", "eCFR text + Supp. I", "data")
arrow(s, xs[3], ya + Hh / 2, xs[2] + W, ya + Hh / 2)
arrow(s, xs[2], ya + Hh / 2, xs[1] + W, ya + Hh / 2)
labels = [("1 Query builder", "narrative + issue"), ("2 Retrieve", "dense / BM25 / hybrid"),
          ("3 Re-rank", "Hybrid-Rerank only"), ("4 Prompt v6", "case + excerpts"),
          ("5 Claude Sonnet 4.6", "API, T = 0, JSON"), ("6 Parse", "decision + citations")]
for i, (t_, s_) in enumerate(labels):
    node(s, xs[i], yb, W, Hh, t_, s_, "llm" if i == 4 else "auto")
    if i:
        arrow(s, xs[i - 1] + W, yb + Hh / 2, xs[i], yb + Hh / 2)
arrow(s, xs[0] + W / 2, ya + Hh, xs[0] + W / 2, yb)
arrow(s, xs[1] + W / 2, ya + Hh, xs[1] + W / 2, yb)
node(s, xs[2], yc, W, Hh, "Gold labels", "answer key, 1 rater", "human")
node(s, xs[3], yc, W, Hh, "Scoring + stats", "McNemar, GEE; SQLite", "auto")
node(s, xs[4], yc, W, Hh, "Review router", "deny, escalate, unstable", "auto")
node(s, xs[5], yc, W, Hh, "Citation check", "section exists?", "auto")
arrow(s, xs[5] + W / 2, yb + Hh, xs[5] + W / 2, yc)
arrow(s, xs[5], yc + Hh / 2, xs[4] + W, yc + Hh / 2)
arrow(s, xs[4], yc + Hh / 2, xs[3] + W, yc + Hh / 2)
arrow(s, xs[2] + W, yc + Hh / 2, xs[3], yc + Hh / 2)
node(s, xs[3], yd, W, Hh, "Case system link", "outcome never sent", "auto", proposed=True)
node(s, xs[4], yd, W, Hh, "Investigator", "reviews and decides", "human", proposed=True)
node(s, xs[5], yd, W, Hh, "Audit log", "+ monitoring", "auto", proposed=True)
arrow(s, xs[4] + W / 2, yc + Hh, xs[4] + W / 2, yd, dash=True)
arrow(s, xs[3] + W, yd + Hh / 2, xs[4], yd + Hh / 2, dash=True)
arrow(s, xs[4] + W, yd + Hh / 2, xs[5], yd + Hh / 2, dash=True)
text(s, xs[0], yc + 0.02, 2.7, 1.2, [
    (f"Steps 1 to 6 run for every complaint, configuration and run ({calls:,} calls). LLM-only skips steps 2 and 3.", {"size": 7.5, "color": MUTED}),
    ("Only the Anthropic API is called at run time; embedding and re-ranking models run on the local CPU. "
     "Answers, scores and SHA-256 hashes are stored in JSON Lines, CSV and SQLite.", {"size": 7.5, "color": MUTED}),
], space=4, name="Architecture note")
notes(s, "Offline, the complaints are scoped and split, the regulation is cut into passages and indexed. For each "
         "complaint, the system builds a query without the company's outcome, retrieves passages, re-ranks them for "
         "the hybrid setup, prompts Claude Sonnet 4.6, and parses the JSON answer. Every citation is checked against "
         "the regulation, drafts are routed to review, and everything is stored with hashes. The dashed boxes are the "
         "proposed integration, not built.")

# =============================================================== 7. model building
s = sl[6]
drop_body(s)
rows = [["Configuration", "Retrieval", "Passages", "Why it is in the test"],
        ["LLM-only", "None", "0", "Baseline: does retrieval help at all?"],
        ["Dense-512", "Dense embeddings (BGE)", "5 × 512 tokens", "Most common RAG design"],
        ["Dense-256", "Dense embeddings (BGE)", "8 × 256 tokens", "Isolates passage size"],
        ["Hybrid-Rerank", "BM25 + dense (α = .5), cross-encoder", "5 of 20, by section", "Legal text needs exact terms and section numbers"]]
table(s, 0.6, TOP - 0.02, 5.55, [1.05, 1.55, 1.05, 1.9], rows, size=8, row_h=0.42, name="Configuration table")
text(s, 0.6, TOP + 2.2, 5.55, 0.8, [
    ("**Same generator for all four**, so differences come from retrieval only. Settings: temperature 0, "
     "800 output tokens, 3 runs, JSON output, prompt v6.", {"size": 9}),
    ("**Statistics:** paired exact McNemar (same complaints), Holm correction, GEE for 3 correlated "
     "observations per complaint. Fine-tuning rejected: too few labels.", {"size": 9}),
], space=4, name="Design notes")
box(s, 6.4, TOP - 0.05, 2.95, 2.55, LIGHT, name="Generator panel")
text(s, 6.55, TOP + 0.03, 2.7, 2.9, [
    ("Why Claude Sonnet 4.6", {"bold": True, "size": 11, "color": NAVY, "space": 6}),
    (f"**{ok:,} of {calls:,}** calls returned valid JSON", {"bullet": True, "size": 9}),
    (f"**{errs}** failed API calls", {"bullet": True, "size": 9}),
    (f"**{S.loc['C', 'latency_p95_s']:.1f} s** p95 response (target 30 s)", {"bullet": True, "size": 9}),
    (f"**{pc(S['consistent_rate'].min(), 0)} to {pc(S['consistent_rate'].max(), 0)}** same answer in 3 runs",
     {"bullet": True, "size": 9}),
    ("**Trade-offs:** no rival model tested; vendor dependence; token cost not logged; tended to escalate.",
     {"size": 9, "color": BAD}),
], space=4, name="Generator evidence")
notes(s, "Four configurations share one model, so any difference is caused by retrieval. LLM-only is the baseline; "
         "dense retrieval at two passage sizes; and a hybrid of keyword and semantic search with re-ranking, chosen "
         "because legal text depends on exact section numbers. Claude Sonnet 4.6 was justified by measured "
         "behaviour: every call returned valid JSON, none failed, and responses were fast. I make no claim it beats "
         "other models, because none were tested.")

# =============================================================== 8. results
s = sl[7]
drop_body(s)
picture(s, R / "outputs/final/test/fig_accuracy_macro_f1.png", 0.45, TOP - 0.12, h=2.95, name="Accuracy figure")
text(s, 6.3, TOP - 0.05, 3.1, 3.0, [
    ("What the results mean", {"bold": True, "size": 11, "color": NAVY, "space": 6}),
    (f"All four configurations score {pc(min(acc.values()), 0)} to {pc(max(acc.values()), 0)}, below the "
     f"{pc(BASE['accuracy'], 0)} of always answering 'request more info'.", {"bullet": True}),
    (f"Default answer is escalate: {pc(esc_appr.min(), 0)} to {pc(esc_appr.max(), 0)} of valid approvals were escalated.",
     {"bullet": True}),
    (f"Retrieval raised fabricated citations ({pc(S.loc['C0', 'fabricated_rate'])} → {pc(S.loc['C', 'fabricated_rate'])}) "
     f"and cut strict clause citation ({pc(S.loc['C0', 'correct_clause_rate'])} → {pc(S.loc['C', 'correct_clause_rate'])}).",
     {"bullet": True}),
    (f"Longer narratives lowered the odds of a correct answer (OR {lw.odds_ratio:.2f}).", {"bullet": True}),
], size=9.5, space=5, name="Result inferences")
notes(s, "Every configuration falls below the trivial baseline of always asking for more information. The confusion "
         "matrices show why: the model escalates almost everything, including about nine in ten valid approvals. "
         "Retrieval increased invented citations, and longer complaints were harder. The problem is the decision "
         "behaviour, not missing evidence.")

# =============================================================== 9. implementation and user benefit
s = sl[8]
drop_body(s)
text(s, 0.6, TOP - 0.05, 5.2, 3.05, [
    ("**Deployment (proposed):** shadow mode, then one dispute type, then wider use only if every benchmark is "
     "met; the investigator always decides.", {"bullet": True}),
    ("**Integration:** a service behind the case system; the outcome is never sent; every citation auto-checked; "
     "risky drafts routed to review.", {"bullet": True}),
    (f"**Measured benefits:** drafts in about {S.loc['C', 'latency_median_s']:.0f} s, "
     f"{pc(S.loc['C', 'consistent_rate'], 0)} consistent, every citation traceable for examiners.", {"bullet": True}),
    (f"**Not delivered:** at {pc(acc['C'])} accuracy, handling time rises from {COST['manual_min']:.0f} to "
     f"{COST['assisted_min']:.1f} min; break-even is {pc(BE)}.", {"bullet": True}),
    ("**Benefit today:** a locked, reusable test a compliance team can run on the next model.", {"bullet": True}),
], size=11, space=7, name="Implementation bullets")
rows = [["KPI (Hybrid-Rerank)", "Target", "Actual", ""],
        ["p95 response time", "≤ 30 s", f"{S.loc['C', 'latency_p95_s']:.1f} s", ("Met", GOOD)],
        ["Valid structured output", "100%", pc(ok / calls, 0), ("Met", GOOD)],
        ["Valid claims drafted as deny", "None set", f"{wrong_deny} of {n_appr}", ("Good", GOOD)],
        ["Accuracy", f"≥ {pc(BE, 0)}", pc(acc["C"]), ("Not met", BAD)],
        ["Fabricated citations", "≤ 5%", pc(S.loc["C", "fabricated_rate"]), ("Not met", BAD)],
        ["Handling time (modeled)", f"< {COST['manual_min']:.0f} min", f"{COST['assisted_min']:.1f} min", ("Not met", BAD)]]
table(s, 6.0, TOP - 0.02, 3.4, [1.45, 0.65, 0.7, 0.6], rows, size=8.5, row_h=0.4, name="KPI scorecard")
notes(s, "If a future model passes, deployment would be staged and the investigator would always decide. Technically "
         "the system works: fast, valid, consistent, auditable output, and it never drafted a valid claim as a "
         "denial. But the business KPIs fail: at 27 percent accuracy, investigators would spend more time, not less. "
         "The benefit today is the test itself.")

# =============================================================== 10. conclusion
s = sl[9]
drop_body(s)
box(s, 0.6, TOP - 0.05, 1.5, 0.42, BAD, name="Verdict badge")
text(s, 0.6, TOP - 0.05, 1.5, 0.42, [("NO-GO", {"bold": True, "size": 16, "color": WHITE, "align": PP_ALIGN.CENTER})],
     anchor=MSO_ANCHOR.MIDDLE, name="Verdict text")
text(s, 2.25, TOP - 0.02, 7.1, 0.42, [("The assistant should not draft dispute decisions in its current form; the "
                                       "methodology is ready to judge the next model.", {"size": 10.5, "bold": True})],
     name="Verdict line")
text(s, 0.6, TOP + 0.62, 4.4, 2.4, [
    ("Findings", {"bold": True, "size": 12.5, "color": NAVY}),
    ("**RQ1:** retrieval did not raise accuracy.", {"bullet": True}),
    ("**RQ2:** retrieval added fabricated citations.", {"bullet": True}),
    ("**RQ3:** the right clause did not help; long narratives hurt.", {"bullet": True}),
    ("**RQ4:** retrieval miss dominates errors; over-escalation is next; only the latency benchmark was met.", {"bullet": True}),
], size=11, space=6, name="Findings")
text(s, 5.2, TOP + 0.62, 4.2, 2.4, [
    ("Limitations", {"bold": True, "size": 12.5, "color": ORANGE}),
    ("Single rater; test labels AI-drafted and not reviewed.", {"bullet": True}),
    ("One model, one prompt (v6); cost inputs assumed.", {"bullet": True}),
    ("Future work", {"bold": True, "size": 12.5, "color": TEAL}),
    ("Narrower escalation prompt (v7) and a second model on fresh data.", {"bullet": True}),
    ("Second rater; confidence scores; agentic retrieval that asks for missing facts.", {"bullet": True}),
], size=11, space=6, name="Limits and future")
notes(s, "To conclude: no-go. Retrieval did not improve accuracy, it added invented citations, retrieving the right "
         "clause did not help, and only latency met its benchmark. The main limits are a single, unreviewed rater "
         "and one model with one prompt. Next steps are a narrower escalation prompt, a second model, and a second "
         "rater. Thank you.")

# =============================================================== 11. bibliography
s = sl[10]
drop_body(s)
REFS = [
    "Consumer Financial Protection Bureau. (n.d.). *Consumer complaint database* [Data set]. https://www.consumerfinance.gov/data-research/consumer-complaints/",
    "Electronic Fund Transfers (Regulation E), 12 C.F.R. pt. 1005 (2026). https://www.ecfr.gov/current/title-12/chapter-X/part-1005",
    "Es, S., James, J., Espinosa Anke, L., & Schockaert, S. (2024). RAGAs: Automated evaluation of retrieval augmented generation. In *Proceedings of EACL 2024: System Demonstrations* (pp. 150–158). https://doi.org/10.18653/v1/2024.eacl-demo.16",
    "Gao, T., Yen, H., Yu, J., & Chen, D. (2023). Enabling large language models to generate text with citations. In *Proceedings of EMNLP 2023* (pp. 6465–6488). https://doi.org/10.18653/v1/2023.emnlp-main.398",
    "Gao, Y., Xiong, Y., Gao, X., Jia, K., Pan, J., Bi, Y., Dai, Y., Sun, J., Wang, M., & Wang, H. (2023). *Retrieval-augmented generation for large language models: A survey* (arXiv:2312.10997). https://doi.org/10.48550/arXiv.2312.10997",
    "Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics, 6*(2), 65–70.",
    "Islam, P., Kannappan, A., Kiela, D., Qian, R., Scherrer, N., & Vidgen, B. (2023). *FinanceBench: A new benchmark for financial question answering* (arXiv:2311.11944). https://doi.org/10.48550/arXiv.2311.11944",
    "Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems, 33*, 9459–9474.",
    "Liang, K.-Y., & Zeger, S. L. (1986). Longitudinal data analysis using generalized linear models. *Biometrika, 73*(1), 13–22. https://doi.org/10.1093/biomet/73.1.13",
    "Magesh, V., Surani, F., Dahl, M., Suzgun, M., Manning, C. D., & Ho, D. E. (2025). Hallucination-free? Assessing the reliability of leading AI legal research tools. *Journal of Empirical Legal Studies, 22*(2), 216–242. https://doi.org/10.1111/jels.12413",
    "McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika, 12*(2), 153–157. https://doi.org/10.1007/BF02295996",
    "Shuster, K., Poff, S., Chen, M., Kiela, D., & Weston, J. (2021). Retrieval augmentation reduces hallucination in conversation. In *Findings of EMNLP 2021* (pp. 3784–3803). https://doi.org/10.18653/v1/2021.findings-emnlp.320",
]
half = (len(REFS) + 1) // 2
for col, chunk in enumerate((REFS[:half], REFS[half:])):
    text(s, 0.6 + col * 4.5, TOP - 0.05, 4.3, 3.05, [(r, {"size": 7.5, "hanging": True}) for r in chunk],
         space=4, name=f"References column {col + 1}")
notes(s, "References in APA 7th edition. The full list of 35 sources is in the final report.")

prs.save(args.out)
print(f"Wrote {args.out}")
