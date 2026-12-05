"""Draw the two system figures for the final report, at print size.

    python scripts/06_pipeline_diagram.py
        -> outputs/final/fig_pipeline.png       end-to-end pipeline, six stages (rubric view)
        -> outputs/final/fig_architecture.png   system architecture: components, integrations, data flow

Both figures are laid out in inches on a 6.5 in wide canvas (the printable width of the report page)
and saved at 300 dpi, so Word places them at 100% and no text is shrunk. Fonts are 7.5 pt or larger.

Border style says what exists: a solid border is implemented and was exercised in this study; a
dashed border is proposed for deployment and was not built. Fill colour says who performs the step.
Every label names a real module, file or setting in this repository.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

from dispute_rag.viz import TEXT, TEXT_2, apply_style  # noqa: E402

W = 6.5
FILL = {"data": "#eaf2fb", "auto": "#f2f2f0", "llm": "#e6f6ef", "human": "#fdf0e8", "store": "#ffffff"}
EDGE = {"data": "#2a78d6", "auto": "#52514e", "llm": "#1baf7a", "human": "#eb6834", "store": "#52514e"}
KIND_LABEL = {"data": "Data source", "auto": "Automated (Python)", "llm": "Language model call",
              "human": "Human step"}


def canvas(h: float):
    fig = plt.figure(figsize=(W, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, lines=(), kind="auto", proposed=False, title_size=8.2, size=7.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=FILL[kind], ec=EDGE[kind], lw=1.6 if not proposed else 1.3,
                                ls="--" if proposed else "-"))
    if lines:
        ax.text(x + w / 2, y + h - 0.13, title, ha="center", va="top", fontsize=title_size,
                fontweight="bold", color=TEXT)
        ax.text(x + w / 2, y + h - 0.33, "\n".join(lines), ha="center", va="top", fontsize=size,
                color=TEXT, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=size, color=TEXT,
                linespacing=1.3)


def arrow(ax, p, q, style="-|>", color=TEXT_2, lw=1.2, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=10, lw=lw, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))


def legend(ax, y, kinds=("data", "auto", "llm", "human"), proposed=True):
    handles = [Patch(fc=FILL[k], ec=EDGE[k], lw=1.4, label=KIND_LABEL[k]) for k in kinds]
    handles.append(Line2D([0], [0], color=TEXT, lw=1.4, label="Solid border: implemented"))
    if proposed:
        handles.append(Line2D([0], [0], color=TEXT, lw=1.4, ls="--", label="Dashed: proposed, not built"))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=3, fontsize=7.5,
              frameon=False, handlelength=1.6, columnspacing=1.2, bbox_transform=ax.transAxes)


# -------------------------------------------------------------------------------------------------
# Figure 1: the six-stage pipeline
# -------------------------------------------------------------------------------------------------
STAGES = [
    ("1  Data", "data", False, ["CFPB complaint export", "(1,610,649 rows, local CSV)", "Regulation E and",
                                "Supplement I (eCFR)"]),
    ("2  Preprocessing", "auto", False, ["3 Reg E products, 3 dispute", "types, 40-600 words,",
                                         "de-duplication, redactions kept;", "seeded dev / test split"]),
    ("3  EDA", "auto", False, ["Cleaning funnel, length,", "redaction, type mix,", "gold vs company response",
                               "-> design decisions"]),
    ("4  Feature engineering", "auto", False, ["Query = narrative + issue", "(company response withheld);",
                                               "chunks 512 / 256 / section;", "dense (BGE) + BM25 indexes"]),
    ("5  Model", "llm", False, ["4 retrieval conditions,", "Claude Sonnet 4.6,", "T = 0, JSON output,",
                                "3 runs, prompt v6"]),
    ("6  Deployment", "human", True, ["Draft + citations ->", "review routing ->", "investigator decides;",
                                      "evidence audit log"]),
]


def pipeline(out: Path) -> None:
    H = 4.75
    fig, ax = canvas(H)
    bw, bh, gx = 1.88, 1.0, 0.33
    x0 = (W - 3 * bw - 2 * gx) / 2
    rows = (2.78, 1.02)  # y of the two rows
    pos = []
    for i, (title, kind, prop, lines) in enumerate(STAGES):
        r, c = divmod(i, 3)
        x, y = x0 + c * (bw + gx), rows[r]
        box(ax, x, y, bw, bh, title, lines, kind, proposed=prop)
        pos.append((x, y))
        if c:
            arrow(ax, (x - gx + 0.02, y + bh / 2), (x - 0.02, y + bh / 2))
    # row 1 -> row 2 connector (stage 3 -> stage 4)
    (x3, y3), (x4, y4) = pos[2], pos[3]
    mid = (y3 + y4 + bh) / 2
    ax.plot([x3 + bw / 2, x3 + bw / 2, x4 + bw / 2], [y3, mid, mid], color=TEXT_2, lw=1.2)
    arrow(ax, (x4 + bw / 2, mid), (x4 + bw / 2, y4 + bh + 0.01))
    # gold labels feed the evaluation; drawn above stage 2 where the sample is fixed
    gx_, gy_ = pos[1][0], rows[0] + bh + 0.14
    box(ax, gx_ + 0.14, gy_, bw - 0.28, 0.3, "Gold labels (single rater)", kind="human", size=7.6)
    arrow(ax, (gx_ + bw / 2, gy_), (gx_ + bw / 2, rows[0] + bh + 0.01))
    ex, ey, eh = pos[4][0], 0.44, 0.44
    box(ax, ex - 0.02, ey, bw + 0.04, eh, "Evaluation: accuracy, macro-F1,\ngrounding, McNemar (Holm), GEE",
        kind="auto", size=7.5)
    arrow(ax, (ex + bw / 2, rows[1]), (ex + bw / 2, ey + eh + 0.01))
    # storage strip
    ax.add_patch(FancyBboxPatch((x0, 0.05), 3 * bw + 2 * gx, 0.28, boxstyle="round,pad=0.01,rounding_size=0.05",
                                fc="white", ec=TEXT_2, lw=0.9, ls=":"))
    ax.text(W / 2, 0.19, "Storage: JSONL / CSV run outputs  |  SQLite analysis database  |  "
            "protocol lock (SHA-256 of 18 files)", ha="center", va="center", fontsize=7.5, color=TEXT)
    legend(ax, 4.3 / H, proposed=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)


# -------------------------------------------------------------------------------------------------
# Figure 2: system architecture
# -------------------------------------------------------------------------------------------------
def band(ax, y, h, label):
    """A horizontal layer with its name written vertically in the left gutter (keeps arrows clear of text)."""
    ax.add_patch(FancyBboxPatch((0.06, y), W - 0.12, h, boxstyle="round,pad=0.0,rounding_size=0.05",
                                fc="#fafaf8", ec="#d8d7d2", lw=0.8))
    ax.text(0.25, y + h / 2, label, ha="center", va="center", rotation=90, fontsize=7.6, fontweight="bold",
            color=TEXT_2, linespacing=1.2)


def architecture(out: Path) -> None:
    H = 7.3
    fig, ax = canvas(H)
    L, R, g3 = 0.5, W - 0.12, 0.3
    w3 = (R - L - 2 * g3) / 3
    cx = [L + i * (w3 + g3) for i in range(3)]          # left edge of the three columns
    mid = [x + w3 / 2 for x in cx]
    g4 = 0.22
    w4 = (R - L - 3 * g4) / 4
    dx = [L + i * (w4 + g4) for i in range(4)]

    band(ax, 5.92, 0.8, "Data\nsources")
    band(ax, 4.74, 1.06, "Offline\nbuild")
    band(ax, 2.42, 2.2, "Inference per complaint\n(pipeline.py)")
    band(ax, 0.9, 1.4, "Evaluation\nand storage")
    band(ax, 0.06, 0.72, "Proposed\n(not built)")

    # A. data sources (local files; nothing is downloaded at run time)
    box(ax, cx[0], 6.0, 2 * w3 + g3, 0.64, "CFPB complaint export (local file)",
        ["raw/cfpb/complaints.csv, 1,610,649 rows"], "data")
    box(ax, cx[2], 6.0, w3, 0.64, "Regulation E text", ["12 CFR 1005 + Supp. I"], "data")

    # B. offline build
    yb, hb = 4.82, 0.88
    box(ax, cx[0], yb, w3, hb, "cfpb_cases.py", ["scope, clean, de-dup,", "seeded split -> cases"], "auto")
    box(ax, cx[1], yb, w3, hb, "retriever.py (index)", ["FAISS on bge-base-en-v1.5", "embeddings + BM25Okapi"], "auto")
    box(ax, cx[2], yb, w3, hb, "corpus.py", ["chunks: 512 / 256 tokens", "or by section; refs kept"], "auto")
    arrow(ax, (mid[0], 6.0), (mid[0], yb + hb + 0.01))
    arrow(ax, (mid[2], 6.0), (mid[2], yb + hb + 0.01))
    arrow(ax, (cx[2] - 0.01, yb + hb / 2), (cx[1] + w3 + 0.01, yb + hb / 2))

    # C. inference, row 1 (left to right) and row 2 (right to left)
    y1, h1 = 3.66, 0.84
    box(ax, cx[0], y1, w3, h1, "1  Query builder", ["dispute type, product,", "issue + narrative"], "auto")
    box(ax, cx[1], y1, w3, h1, "2  Retrieve", ["dense, BM25 or hybrid", "(0.5 dense + 0.5 BM25)"], "auto")
    box(ax, cx[2], y1, w3, h1, "3  Re-rank", ["Hybrid-Rerank only:", "MiniLM, top 20 -> k = 5"], "auto")
    arrow(ax, (mid[0], yb), (mid[0], y1 + h1 + 0.01))
    arrow(ax, (mid[1], yb), (mid[1], y1 + h1 + 0.01))
    arrow(ax, (cx[0] + w3 + 0.01, y1 + h1 / 2), (cx[1] - 0.01, y1 + h1 / 2))
    arrow(ax, (cx[1] + w3 + 0.01, y1 + h1 / 2), (cx[2] - 0.01, y1 + h1 / 2))
    y2, h2 = 2.5, 0.9
    box(ax, cx[2], y2, w3, h2, "4  Prompt assembly", ["prompt v6 + CASE +", "EXCERPTS (none for", "LLM-only)"], "auto")
    box(ax, cx[1], y2, w3, h2, "5  LLM client (llm.py)", ["Anthropic Messages API,", "claude-sonnet-4-6, T = 0,", "800 tokens, 6 retries"], "llm")
    box(ax, cx[0], y2, w3, h2, "6  Parse (schemas.py)", ["JSON -> determination,", "reasoning, cited", "sections (pydantic)"], "auto")
    arrow(ax, (mid[2], y1), (mid[2], y2 + h2 + 0.01))
    arrow(ax, (cx[2] - 0.01, y2 + h2 / 2), (cx[1] + w3 + 0.01, y2 + h2 / 2))
    arrow(ax, (cx[1] - 0.01, y2 + h2 / 2), (cx[0] + w3 + 0.01, y2 + h2 / 2))

    # D. evaluation, controls and storage
    yd, hd = 0.98, 0.86
    box(ax, dx[0], yd, w4, hd, "Citation check", ["refs.py: does each", "cited section exist?"], "auto", size=7.5)
    box(ax, dx[1], yd, w4, hd, "Review router", ["evaluate.py: deny,", "escalate, more info,", "fabricated, unstable"], "auto", size=7.5)
    box(ax, dx[2], yd, w4, hd, "Scoring + stats", ["McNemar, Wilson,", "GEE, cost model"], "auto", size=7.5)
    box(ax, dx[3], yd, w4, hd, "Storage", ["run JSONL / CSV,", "SQLite, protocol", "lock (SHA-256)"], "store", size=7.5)
    arrow(ax, (dx[0] + w4 / 2, y2), (dx[0] + w4 / 2, yd + hd + 0.01))
    for i in range(3):
        arrow(ax, (dx[i] + w4 + 0.01, yd + hd / 2), (dx[i + 1] - 0.01, yd + hd / 2))
    gxl = dx[2] + 0.08
    ax.add_patch(FancyBboxPatch((gxl, 1.95), w4 - 0.16, 0.26, boxstyle="round,pad=0.01,rounding_size=0.04",
                                fc=FILL["human"], ec=EDGE["human"], lw=1.2))
    ax.text(dx[2] + w4 / 2, 2.08, "gold labels", ha="center", va="center", fontsize=7.5, color=TEXT)
    arrow(ax, (dx[2] + w4 / 2, 1.95), (dx[2] + w4 / 2, yd + hd + 0.01))

    # E. proposed deployment integration
    ye, he = 0.14, 0.56
    labels = ["Case-management\nconnector", "Investigator\nreview screen", "Decision and\nevidence audit log",
              "Monitoring:\ndrift, accuracy"]
    for i, lab in enumerate(labels):
        box(ax, dx[i], ye, w4, he, lab, kind="human" if i == 1 else "auto", proposed=True, size=7.5)
    arrow(ax, (dx[1] + w4 / 2, yd), (dx[1] + w4 / 2, ye + he + 0.01), ls="--")

    legend(ax, 6.78 / H, kinds=("data", "auto", "llm", "human"), proposed=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def main() -> None:
    apply_style()
    out = Path("outputs/final")
    out.mkdir(parents=True, exist_ok=True)
    pipeline(out / "fig_pipeline.png")
    architecture(out / "fig_architecture.png")
    print("Wrote outputs/final/fig_pipeline.png and outputs/final/fig_architecture.png")


if __name__ == "__main__":
    main()
