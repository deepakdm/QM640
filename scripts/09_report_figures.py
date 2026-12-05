"""Redraw the report's data figures from saved result tables, at the report's print size.

    python scripts/09_report_figures.py            # -> outputs/final/figures/*.png

Why this script exists: the analysis scripts (01b, 04) draw their figures when they compute the
numbers. Re-running them needs the raw CFPB export (01b) or would re-fit the driver model (04). This
script only reads the tables those scripts already saved, so it needs no dataset, no API key and no
model, and it cannot change a result. Every figure is drawn at 6.5 in wide (the printable width of a
US Letter page with 1 in margins) and saved at 300 dpi, so no text is shrunk when Word places it.
Conditions carry their display names (LLM-only, Dense-512, Dense-256, Hybrid-Rerank).

Inputs (all written earlier in the pipeline):
    outputs/eda_test/cleaning_log.csv, dispute_type_mix.csv, gold_vs_company_response.csv  (01b)
    data/cases/test/selection_report.json                                              (01c)
    outputs/reports_test/rq3_drivers_odds_ratios.csv, rq4_failure_modes.csv            (04)
    outputs/final/test/condition_summary.csv                                           (05)
    outputs/runs_test/hybrid_rerank_512/per_case_metrics.csv                           (03)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dispute_rag.business_model import Assumptions, breakeven_accuracy, cost_per_case, sensitivity  # noqa: E402
from dispute_rag.final_analysis import ORDER  # noqa: E402
from dispute_rag.viz import disp  # noqa: E402
from dispute_rag.viz import CONDITION_COLORS, SERIES, TEXT, TEXT_2, apply_style, finish  # noqa: E402

W = 6.5  # inches: printable width of the report page

TERM_LABEL = {
    "config_B": "Dense-256 (vs Dense-512)",
    "config_C": "Hybrid-Rerank (vs Dense-512)",
    "clause_in_context": "Governing clause retrieved",
    "dispute_error_resolution": "Error resolution (vs unauthorized)",
    "dispute_incorrect_amount": "Incorrect amount (vs unauthorized)",
    "log_words_c": "Narrative length (log, centred)",
    "ambiguous": "Flagged ambiguous by rater",
}
FAIL_LABEL = {
    "clause_miss": "Clause miss (no retrieval)", "retrieval_miss": "Retrieval miss",
    "right_clause_wrong_reasoning": "Right clause, wrong reasoning", "over_escalation": "Over-escalation",
    "fabricated_citation": "Fabricated citation",
}
TYPE_LABEL = {"unauthorized_transaction": "Unauthorized transaction", "error_resolution": "Error resolution",
              "incorrect_amount": "Incorrect amount"}
DET_LABEL = {"approve_dispute": "Approve", "deny_dispute": "Deny", "request_more_info": "More info",
             "escalate": "Escalate", "partial_credit": "Partial credit"}


def funnel(eda: Path, sel: Path, out: Path) -> None:
    log = pd.read_csv(eda / "cleaning_log.csv")
    labels, vals = list(log["description"]), list(log["rows"].astype(int))
    if sel.exists():
        s = json.loads(sel.read_text())
        if s.get("sampled"):
            labels.append(f"Stratified test sample (seed {s.get('seed')})")
            vals.append(int(s["sampled"]))
    labels = [lab.replace("Issue / sub-issue mapped to one of seven dispute types",
                          "Issue mapped to a dispute type") for lab in labels]
    labels, vals = labels[::-1], np.array(vals[::-1])
    fig, ax = plt.subplots(figsize=(W, 3.9))
    ax.barh(labels, vals, color=SERIES[0], height=0.62)
    for y, v in enumerate(vals):
        ax.text(v * 1.15, y, f"{int(v):,}", va="center", fontsize=8, color=TEXT)
    ax.set_xscale("log")
    ax.set_xlim(100, vals.max() * 8)
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([1e2, 1e3, 1e4, 1e5, 1e6]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda x, _: {1e2: "100", 1e3: "1k", 1e4: "10k", 1e5: "100k", 1e6: "1M"}.get(x, "")))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.tick_params(axis="y", labelsize=8)
    ax.set_xlabel("Complaints remaining (log scale)")
    ax.set_title("Complaints remaining after each cleaning step")
    ax.grid(axis="y", visible=False)
    finish(fig, out)


def mix(eda: Path, out: Path) -> None:
    m = pd.read_csv(eda / "dispute_type_mix.csv", index_col=0).sort_values("Candidate pool")
    y = np.arange(len(m))
    fig, ax = plt.subplots(figsize=(W, 3.0))
    for k, (col, lab, off) in enumerate((("Candidate pool", "Candidate pool (n = 18,486)", 0.2),
                                         ("Study sample", "Test sample (n = 290)", -0.2))):
        ax.barh(y + off, m[col] * 100, height=0.38, color=SERIES[k], label=lab)
        for yy, v in zip(y + off, m[col] * 100):
            ax.text(v + 0.8, yy, f"{v:.1f}%", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, [TYPE_LABEL.get(t, t) for t in m.index])
    ax.set_xlim(0, 80)
    ax.set_xlabel("Share of complaints (%)")
    ax.set_title("Dispute-type mix: candidate pool vs test sample")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", visible=False)
    finish(fig, out)


def gold_vs_company(eda: Path, out: Path) -> None:
    ct = pd.read_csv(eda / "gold_vs_company_response.csv", index_col=0)
    ct = ct.reindex([d for d in DET_LABEL if d in ct.index])
    fig, ax = plt.subplots(figsize=(W, 3.0))
    im = ax.imshow(ct.to_numpy(), cmap="Blues", aspect="auto")
    ax.set_xticks(range(ct.shape[1]), [c.replace("Closed with ", "").capitalize() for c in ct.columns], fontsize=8)
    ax.set_yticks(range(ct.shape[0]), [DET_LABEL[r] for r in ct.index], fontsize=8)
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.iat[i, j]
            r, g, b, _ = im.cmap(im.norm(v))
            ax.text(j, i, str(v), ha="center", va="center", fontsize=9,
                    color="white" if (0.2126 * r + 0.7152 * g + 0.0722 * b) < 0.5 else TEXT)
    ax.grid(False)
    ax.set_xlabel("Company response (CFPB field, closed with ...)")
    ax.set_ylabel("Gold determination")
    ax.set_title("Gold determination vs what the company did (test set)")
    finish(fig, out)


def forest(rep: Path, out: Path) -> None:
    orr = pd.read_csv(rep / "rq3_drivers_odds_ratios.csv", index_col=0).drop(index="const", errors="ignore")
    fig, ax = plt.subplots(figsize=(W, 0.38 * len(orr) + 1.3))
    y = np.arange(len(orr))[::-1]
    sig = orr["p_value"] < 0.05
    for yy, (_, r), s in zip(y, orr.iterrows(), sig):
        ax.errorbar(r["odds_ratio"], yy, xerr=[[r["odds_ratio"] - r["or_ci_low"]], [r["or_ci_high"] - r["odds_ratio"]]],
                    fmt="o", color=SERIES[0] if s else TEXT_2, ecolor=TEXT_2, capsize=3, ms=6)
        ax.text(5.6, yy, f"OR {r['odds_ratio']:.2f}, p = {r['p_value']:.3f}" if r["p_value"] >= 0.001
                else f"OR {r['odds_ratio']:.2f}, p < .001", va="center", fontsize=7.5, color=TEXT)
    ax.axvline(1, color=TEXT, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xlim(0.15, 20)
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.25, 0.5, 1, 2, 4]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks(y, [TERM_LABEL.get(t, t) for t in orr.index], fontsize=8)
    ax.set_xlabel("Odds ratio for a correct determination (log scale, 95% CI)")
    ax.set_title("Drivers of correct determinations, retrieval conditions (GEE)")
    finish(fig, out)


def failures(rep: Path, out: Path) -> None:
    ft = pd.read_csv(rep / "rq4_failure_modes.csv", index_col=0).reindex(list(ORDER))
    cats = [c for c in FAIL_LABEL if c in ft.columns]
    fig, ax = plt.subplots(figsize=(W, 3.3))
    left = np.zeros(len(ft))
    names = [disp(c) for c in ft.index]
    for i, cat in enumerate(cats):
        ax.barh(names, ft[cat], left=left, color=SERIES[i], label=FAIL_LABEL[cat], edgecolor="white", linewidth=1)
        left += ft[cat].to_numpy()
    for yy, tot in enumerate(left):
        ax.text(tot + 2, yy, f"{int(tot)}", va="center", fontsize=8, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, left.max() * 1.1)
    ax.set_xlabel("Incorrect determinations (test set, n = 225 per condition)")
    ax.set_title("Failure modes by condition")
    ax.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.24))
    ax.grid(axis="y", visible=False)
    finish(fig, out)


def cost(final_test: Path, runs: Path, out: Path) -> None:
    summ = pd.read_csv(final_test / "condition_summary.csv", index_col=0)
    a = Assumptions()
    c_runs = runs / "hybrid_rerank_512" / "per_case_metrics.csv"
    if c_runs.exists():
        a.review_share = float(pd.read_csv(c_runs)["review_required"].mean())
    be = breakeven_accuracy(a)
    sens = sensitivity(a, np.arange(0.2, 1.0001, 0.05))
    fig, ax = plt.subplots(figsize=(W, 3.4))
    ax.plot(sens.accuracy * 100, sens.minutes_saved_pct * 100, color=SERIES[0], marker="o", ms=3.5)
    ax.axhline(0, color=TEXT, lw=0.8)
    ax.axvline(be * 100, color=TEXT_2, ls="--", lw=1)
    ax.text(be * 100 + 1, ax.get_ylim()[1] * 0.85, f"break-even {be:.0%}", fontsize=8, color=TEXT)
    for c in ("A", "B", "C"):
        if c not in summ.index:
            continue
        x = summ.loc[c, "accuracy"] * 100
        y = cost_per_case(x / 100, a)["minutes_saved_pct"] * 100
        ax.plot([x], [y], "o", color=CONDITION_COLORS[c], ms=8, mec="white", mew=1, zorder=5,
                label=f"{disp(c)}: {x:.1f}% accurate, {y:.0f}% time saved")
    ax.legend(fontsize=8, loc="lower right", title="Observed test-set accuracy", title_fontsize=8)
    ax.set_xlabel("Assistant determination accuracy (%)")
    ax.set_ylabel("Handling time saved (%)")
    ax.set_title("Modeled time saving by accuracy (assumptions, not observed)")
    finish(fig, out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/final/figures")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    apply_style()
    eda, rep = Path("outputs/eda_test"), Path("outputs/reports_test")
    funnel(eda, Path("data/cases/test/selection_report.json"), out / "fig_cleaning_funnel.png")
    mix(eda, out / "fig_dispute_type_mix.png")
    gold_vs_company(eda, out / "fig_gold_vs_company.png")
    forest(rep, out / "fig_driver_forest.png")
    failures(rep, out / "fig_failure_modes.png")
    cost(Path("outputs/final/test"), Path("outputs/runs_test"), out / "fig_cost_sensitivity.png")
    print(f"Wrote report figures to {out}/")


if __name__ == "__main__":
    main()
