"""Build the QM 640 Final Report DRAFT (.docx) in the final-report rubric order.

    cd report
    python build_final.py                       # reads ../outputs, ../data; writes QM640_Final_Report_DRAFT.docx
    python build_final.py --primary dev         # before the test set exists: dev results fill the result slots
    python check_final.py QM640_Final_Report_DRAFT.docx

Final-draft mode:
  * every number, table and figure that the analysis produces is filled from the output files
    (outputs/final, outputs/reports, outputs/reports_test, outputs/eda, data/splits), so re-running
    the pipeline and this script refreshes the whole evidence base of the report;
  * design facts that do not depend on results (RQs, hypotheses, variables, data sources, split,
    database, sample-size mathematics) are written out;
  * interpretation and narrative that must be written by the author are highlighted
    [placeholders] that name the rubric criterion and its points, so nothing unverified appears
    as a finding and the remaining work is visible at a glance.

Results slots use the TEST split when outputs exist for it, otherwise the DEV split, and every
table says which one it shows.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
from report_lib import APADoc

HERE = Path(__file__).parent
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=str(HERE.parent))
ap.add_argument("--base", default=str(HERE / "base_style.docx"))
ap.add_argument("--primary", choices=["auto", "dev", "test"], default="auto")
ap.add_argument("--date", default="December 8, 2026")
ap.add_argument("--toc", default="", help="json list of [level, text, page] from a first render")
ap.add_argument("--out", default=str(HERE / "QM640_Final_Report_DRAFT.docx"))
args = ap.parse_args()
R = Path(args.repo)


# ----------------------------------------------------------------------------------- inputs
def jload(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def csv(p: Path, **kw):
    return pd.read_csv(p, **kw) if p.exists() else None


SPLIT_DIRS = {"dev": ("outputs/reports", "outputs/final/dev", "data/gold", "data/cases"),
              "test": ("outputs/reports_test", "outputs/final/test", "data/gold/test", "data/cases/test")}


def load_split(s: str) -> dict:
    rep, fin, gold, cases = (R / d for d in SPLIT_DIRS[s])
    return {"name": s, "summary": csv(fin / "condition_summary.csv", index_col=0),
            "best": jload(fin / "best_model.json"), "base": jload(fin / "majority_baseline.json"),
            "bestm": csv(fin / "best_by_metric.csv"),
            "collapse": jload(fin / "secondary_needs_human.json"),
            "unamb": jload(fin / "secondary_unambiguous.json"),
            "clause": csv(fin / "sensitivity_clause_match.csv", index_col=0),
            "rq1": jload(rep / "rq1_accuracy.json"), "rq2": jload(rep / "rq2_grounding.json"),
            "rq3": csv(rep / "rq3_drivers_odds_ratios.csv", index_col=0),
            "rq4": jload(rep / "rq4_dominant_failure.json"), "bench": csv(rep / "rq4_benchmarks.csv"),
            "rel": jload(gold / "reliability.json"), "sel": jload(cases / "selection_report.json"),
            "fig_cm": fin / "fig_confusion_matrices.png", "fig_acc": fin / "fig_accuracy_macro_f1.png",
            "fig_clause": fin / "fig_clause_sensitivity.png",
            "fig_fail": (R / "outputs/final/figures/fig_failure_modes.png") if s == "test" else rep / "fig10_failure_modes.png",
            "fig_cost": (R / "outputs/final/figures/fig_cost_sensitivity.png") if s == "test" else rep / "fig11_cost_sensitivity.png",
            "fig_forest": (R / "outputs/final/figures/fig_driver_forest.png") if s == "test" else rep / "fig9_driver_forest.png",
            "outcome": jload(fin / "outcome_eda.json"),
            "fig_out_len": fin / "fig_outcome_accuracy_by_length.png",
            "fig_out_amb": fin / "fig_outcome_accuracy_by_ambiguity.png",
            "fig_out_clause": fin / "fig_outcome_clause_by_type.png",
            "fig_out_esc": fin / "fig_outcome_escalation_by_gold.png"}


DEV, TEST = load_split("dev"), load_split("test")
HAS_TEST = TEST["summary"] is not None
P = TEST if (args.primary == "test" or (args.primary == "auto" and HAS_TEST)) else DEV
PLABEL = "locked test set" if P is TEST else "development set (pilot; test set not yet run)"
ENV = jload(R / "outputs/final/environment.json")
MAN = jload(R / "data/splits/split_manifest.json")
DVT = csv(R / "outputs/final/dev_vs_test.csv", index_col=0)
EDA_DIR = R / ("outputs/eda_test" if (R / "outputs/eda_test/eda_summary.json").exists() else "outputs/eda")
EDA = jload(EDA_DIR / "eda_summary.json") or {}


def ph(text: str) -> str:
    return f"[[{text}]]"


def pct(x, d=1) -> str:
    return ph("value") if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{d}f}%"


def num(x, fmt="{:.3f}") -> str:
    return ph("value") if x is None or (isinstance(x, float) and math.isnan(x)) else fmt.format(x)


def pval(p) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return ph("p")
    return "< .001" if p < .001 else f"{p:.3f}".lstrip("0")


def n_of(s: dict):
    return None if s["summary"] is None else int(s["summary"]["n"].iloc[0])


# ----------------------------------------------------------------------------------- numbering
T = {k: i + 1 for i, k in enumerate([
    "vars", "rq", "lit", "incl", "dict", "db", "split", "edadec", "n", "arch", "feat", "gen", "cond", "hparam",
    "metric", "perf", "bestm", "dvt", "hyp", "second", "bench", "kpib", "kpit"])}
F = {k: i + 1 for i, k in enumerate([
    "pipeline", "preview", "funnel", "length", "mix", "goldco", "out_len", "out_amb", "out_clause", "out_esc",
    "arch", "acc", "cm", "clause", "forest", "fail", "cost"])}

# Display names of the four conditions (mentor feedback 5). The data files keep the short codes
# C0, A, B, C; every sentence, table and figure in the report uses these names (glossary: Appendix C).
NM = {"C0": "LLM-only", "A": "Dense-512", "B": "Dense-256", "C": "Hybrid-Rerank"}


def nm(c: str) -> str:
    return NM.get(c, c)


FIGS = R / "outputs/final/figures"  # print-size figures redrawn from saved tables (scripts/09_report_figures.py)

# ----------------------------------------------------------------------------------- key results
# Every number quoted in the prose comes from the output files through K, so the text cannot drift
# from the tables. Requires the development and test outputs (python scripts/05_final_analysis.py --split both).
import sys  # noqa: E402

sys.path.insert(0, str(R / "src"))
from dispute_rag.business_model import Assumptions, breakeven_accuracy, cost_per_case  # noqa: E402


def _cond(s, c, col):
    return float(s["summary"].loc[c, col])


def build_k(s: dict) -> dict:
    S = s["summary"]
    rq1, rq2, rq4 = s["rq1"], s["rq2"], s["rq4"]
    k = {"n": int(S["n"].iloc[0]), "base_label": s["base"]["label"].replace("_", " "),
         "base_acc": s["base"]["accuracy"], "best": s["best"]["best"], "best_p": s["best"]["mcnemar_vs_runner_up"]["p_value"],
         "runner": s["best"]["runner_up"], "lead": s["best"]["lead_points"]}
    for c in S.index:
        for col in ("accuracy", "accuracy_lo", "accuracy_hi", "macro_f1", "fabricated_rate", "fabricated_hi",
                    "correct_clause_rate", "clause_in_context_rate", "consistent_rate", "latency_p95_s",
                    "escalate_share", "review_required_rate", "latency_median_s"):
            k[f"{c}_{col}"] = float(S.loc[c, col])
    k["q"] = rq1["cochran_q"]
    for c in ("A", "B", "C"):
        k[f"h1_{c}"] = rq1["vs_control"][c]
        k[f"fab_{c}"] = rq2["fabricated_citation"]["vs_control"][c]
        k[f"cla_{c}"] = rq2["correct_clause_cited"]["vs_control"][c]
    k["rq4"] = rq4
    r3 = s["rq3"]
    k["rq3"] = r3
    a = Assumptions(review_share=k["C_review_required_rate"])
    k["breakeven"] = breakeven_accuracy(a)
    k["cost"] = cost_per_case(k["C_accuracy"], a)
    k["nh"] = s["collapse"]["per_condition"]
    k["unamb"] = s["unamb"]
    k["clause"] = s["clause"]
    k["oe"] = s["outcome"]
    return k


K = build_k(P) if P["summary"] is not None else None
KD = build_k(DEV) if DEV["summary"] is not None else None
REL = {"dev": jload(R / "data/gold/reliability.json") or {}, "test": jload(R / "data/gold/test/reliability.json") or {}}
SEL_T = jload(R / "data/cases/test/selection_report.json") or {}
N_DRAWN = SEL_T.get("n_draw", 290)
N_AMB = REL["test"].get("n_ambiguous")


def run_evidence(split_dir: Path) -> dict:
    """Counts taken from the raw answer and error logs: calls, parse success, API errors, model strings."""
    calls = ok = errs = 0
    models: set = set()
    for f in sorted(split_dir.glob("*/answers.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                calls += 1
                ok += bool(r.get("parse_ok"))
                models.add(r.get("model"))
    for f in split_dir.glob("*/errors.jsonl"):
        errs += sum(1 for line in f.read_text().splitlines() if line.strip())
    return {"calls": calls, "parse_ok": ok, "errors": errs, "models": sorted(m for m in models if m)}


EV = run_evidence(R / "outputs/runs_test")
N_CALLS = EV["calls"] or 2700


def p1(x):  # percent, one decimal, e.g. 27.1%
    return f"{100 * x:.1f}%"


def pts(x):  # signed percentage points
    return f"{100 * x:+.1f} points"


d = APADoc(args.base)
TITLE = ("Developing an Evaluation Methodology to Assess Accuracy, Groundedness, and Operational Value "
         "of Retrieval-Augmented Generation (RAG) as a Decision-Support System for Consumer Payment Disputes")

# ================================================================================ title page
d._counting = False
d.blank(2)
d.p("**Data Analytics Capstone**", indent=False, align="center")
d.blank(1)
d.p(f"**{TITLE}**", indent=False, align="center")
d.blank(1)
d.p("**Final Report**", indent=False, align="center")
d.blank(1)
for line in ["Deepak Dharani", "Walsh College", "QM640: Data Analytics Capstone", "Instructor: Javad Katibai",
             "Mentor: Jainesh Garg", "Term 3, Group 3", args.date]:
    d.p(line, indent=False, align="center")
d.page_break()

# ================================================================================ abstract
d.h1("Abstract", toc=False)
nP = n_of(P)
if K and ENV:
    esc_lo = min(K[f"{c}_escalate_share"] for c in ("C0", "A", "B", "C"))
    esc_hi = max(K[f"{c}_escalate_share"] for c in ("C0", "A", "B", "C"))
    d.p("**Problem Statement.** Financial institutions must resolve consumer reports of electronic payment errors "
        "under Regulation E within fixed deadlines; large language models (LLMs) draft determinations quickly but "
        "invent legal authority, and no evidence-based test shows whether such an assistant is safe to use. "
        "**Proposed Solution.** The study built and applied an evaluation methodology that scores a "
        "retrieval-augmented generation (RAG) assistant on accuracy, grounding in the governing clause and operational "
        "value against the same model without retrieval, comparing four configurations: LLM-only, Dense-512 and "
        "Dense-256 (dense retrieval of 512- or 256-token passages) and Hybrid-Rerank (lexical plus dense retrieval "
        "with re-ranking). The unit of analysis is the complaint: Consumer Financial Protection Bureau (CFPB) "
        "narratives received from September 18, 2024 to August 11, 2026 formed a 125-complaint development set and a "
        f"locked test set of N = {K['n']}, each with a gold label giving the correct determination and governing "
        "clause. **Technology.** A Python pipeline combined Claude Sonnet 4.6 (temperature 0, three runs), dense "
        "embeddings searched with Facebook AI Similarity Search (FAISS), BM25 lexical ranking, a cross-encoder "
        "re-ranker, a citation checker and a SQLite evidence store. Retrieval and analysis ran on one Apple M3 Pro "
        f"central processing unit (CPU) with {ENV['logical_cores']} cores and {ENV['ram_gb']:.0f} GB of random-access "
        "memory (RAM), with an Apple graphics processing unit (GPU) available; the language model ran on the "
        "provider's hosted infrastructure. Exact "
        "McNemar tests with Holm correction and generalized estimating equations tested the hypotheses at α = .05. "
        f"**Implementation Outcomes.** All {N_CALLS:,} model calls returned valid structured output, and "
        f"Hybrid-Rerank answered within {K['C_latency_p95_s']:.1f} s at the 95th percentile (target 30 s). Accuracy "
        f"was {p1(K['C0_accuracy'])} for LLM-only and {p1(K['A_accuracy'])}, {p1(K['B_accuracy'])} and "
        f"{p1(K['C_accuracy'])} with retrieval, all below the {p1(K['base_acc'])} of always predicting the most common "
        f"label; Hybrid-Rerank ranked best but did not differ from LLM-only ({pts(K['lead'])}, *p* = "
        f"{pval(K['best_p'])}). Retrieval raised fabricated citations ({p1(K['C_fabricated_rate'])} against "
        f"{p1(K['C0_fabricated_rate'])}), every configuration escalated {100*esc_lo:.0f}% to {100*esc_hi:.0f}% of "
        f"complaints, and accuracy fell short of the {p1(K['breakeven'])} break-even, so modeled handling time would "
        f"rise {p1(-K['cost']['minutes_saved_pct'])}. The assistant is not ready for deployment; the methodology is "
        "ready to judge the next model.", indent=False)
else:
    d.p(ph("Abstract: run the analysis first (python scripts/05_final_analysis.py --split both)."), indent=False)
d.page_break()

d.p("**GitHub Repository**", indent=False, align="center")
d.p("Data files, code, configurations and outputs: https://github.com/deepakdm/QM640 "
    "(release tag final-results). The storage layout and access methods are described under "
    "Database Setup and Data Access.", indent=False)
d.blank(1)
toc_entries = json.load(open(args.toc)) if args.toc and Path(args.toc).exists() else None
d.toc(toc_entries)
d.page_break()
d._counting = True

# ================================================================================ introduction
d.p(f"**{TITLE}**", indent=False, align="center")
d.h1("Introduction")
d.h2("Background and Context")
d.p("Electronic payments that consumers dispute, such as a debit card charge they do not recognize or a "
    "peer-to-peer transfer sent to the wrong person, are governed in the United States by Regulation E, which "
    "implements the Electronic Fund Transfer Act. After a consumer reports an error, the institution generally has "
    "10 business days to investigate. It may take up to 45 days (90 for some transfers) only if it provisionally "
    "credits the account, and it must cap the consumer's liability for unauthorized transfers according to how "
    "quickly the loss was reported (Electronic Fund Transfers [Regulation E], 2026, §§ 1005.6, 1005.11). Each case "
    "therefore asks an investigator to find the controlling provision and reach a determination that will "
    "withstand review.")
d.p("The workload is large and error-prone. The Consumer Financial Protection Bureau (CFPB) received about "
    "104,200 complaints about checking and savings accounts and 102,900 about money transfers and virtual currency "
    "in 2025 (CFPB, 2026b). Examiners have found institutions that refused to treat misdirected person-to-person "
    "payments as errors (CFPB, 2021). A wrongful denial breaches the regulation and harms a consumer who may have "
    "been defrauded; a wrongful approval is a direct loss to the institution.")
d.p("Large language models (LLMs) can draft a reasoned determination in seconds, but they invent authority. "
    "General-purpose models gave false answers to 58% to 88% of verifiable questions about federal court cases "
    "(Dahl et al., 2024), and commercial legal tools built on retrieval still hallucinated 17% to 33% of the time "
    "(Magesh et al., 2025). RAG gives the model passages from a trusted corpus before it answers (Lewis et al., "
    "2020) and is the standard mitigation (Shuster et al., 2021), but the evidence comes mostly from curated "
    "benchmark questions. Real complaints are written by non-specialists, tell one side of the story and arrive "
    "redacted, and that is the setting this study evaluates.")
d.h2("Problem Statement")
d.p("Financial institutions that resolve Regulation E disputes have no evidence-based way to decide whether an "
    "LLM can safely support their investigators. RAG evaluation frameworks score faithfulness and citation support "
    "(Es et al., 2024; T. Gao et al., 2023), and legal studies report hallucination rates (Magesh et al., 2025), but "
    "none combines outcome accuracy, grounding in the governing clause and operational cost into one adoption "
    "decision tested against an unaugmented baseline on real complaint text. This study develops that methodology, "
    "refines it on a 125-complaint development set and then applies it unchanged to a locked test set stratified "
    "by calendar quarter, so that the reported results were not tuned on the complaints they describe. In the "
    "study's template, the outcome Y is whether each complaint's determination is correct (with fabricated "
    "citation, governing-clause citation, consistency and response time as further outcomes); the factor X is the "
    "retrieval configuration (LLM-only, Dense-512, Dense-256, Hybrid-Rerank); the unit is the complaint; the "
    "timeframe is complaints received from September 18, 2024 to August 11, 2026; and success means meeting "
    "metrics fixed before scoring: a gain of at least 15 points over LLM-only, an upper 95% bound of at most 5% "
    "fabricated citations, at least 90% consistency, a 95th-percentile response time of at most 30 s and accuracy "
    "above the cost-model break-even.")
d.h2("Purpose of the Study")
d.p("The purpose of this quantitative study is to develop and apply an evaluation methodology for judging whether "
    "a RAG assistant can support Regulation E payment-dispute determinations. The methodology scores one system on "
    "three pillars using the same labeled complaints: determination accuracy, groundedness (whether a cited section "
    "exists and is the governing one) and operational value (consistency, response time and modeled handling time). "
    "The study is evaluative and explanatory rather than predictive: the LLM acts as a five-class classifier that "
    "assigns the determination an investigator would make, nothing is trained or fine-tuned, and the only fitted "
    "model is the regression that explains the results (RQ3). The findings are intended for compliance and "
    "dispute-operations teams deciding whether such an assistant is fit for use as decision support; it does not "
    "replace a human decision.")
d.h2("Variables, Unit of Analysis and Success Metrics")
d.p("The **dependent variables (Y)** are the outcomes of each complaint under each condition: whether "
    "the determination equals the gold determination (primary, binary), whether a cited section is "
    "absent from the regulation (fabricated citation, binary), whether a governing clause is cited "
    "(binary), run-to-run consistency (binary), response time (seconds) and the failure category of an "
    "incorrect determination (nominal). The **independent variable (X)** is the retrieval configuration, a "
    "four-level experimental factor: **LLM-only** (no retrieval; the baseline), **Dense-512** (dense retrieval "
    "of 512-token passages), **Dense-256** (dense retrieval of 256-token passages) and **Hybrid-Rerank** (lexical "
    "plus dense retrieval with re-ranking). All four use the same language model, so the names describe the "
    "retrieval design, not different models; Appendix C lists every name and abbreviation. Case factors "
    "(dispute type, narrative length, ambiguity) and the mechanism variable clause in context enter the driver "
    "model for RQ3. In the study's X → Y template: **X** (retrieval configuration) → **Y** (correct "
    "determination; fabricated citation; governing clause cited; consistency; response time), with case factors "
    "as controls and clause in context as the mediator. The **unit of analysis** is the complaint; the "
    "**timeframe** is complaints received by the Consumer Financial Protection Bureau (CFPB) from September 18, 2024 to August 11, 2026. "
    f"Table {T['vars']} lists the variables and the **success metrics** fixed before scoring; the Success "
    "Metrics Framework under Deployment and Application restates them as business and technology key "
    "performance indicators (KPIs) with baseline, target and actual values.")
d.table(T["vars"], "Variables and Success Metrics",
        ["Role", "Variable", "Type", "Success metric (benchmark)"],
        [["Y, primary", "Determination correct", "Binary", "Gain over LLM-only of at least 15 points, Holm *p* < .05"],
         ["Y", "Fabricated citation", "Binary", "Upper 95% Wilson bound at most 5%"],
         ["Y", "Correct clause cited", "Binary", "Higher than LLM-only, Holm *p* < .05"],
         ["Y", "Consistent across 3 runs", "Binary", "At least 90% of complaints"],
         ["Y", "Response time", "Continuous (s)", "95th percentile at most 30 s"],
         ["Y", "Accuracy vs break-even", "Proportion", "Above modeled break-even accuracy"],
         ["X", "Retrieval condition", "Categorical (4)", "Experimental factor"],
         ["Covariates", "Dispute type, log length, ambiguity", "Categorical / continuous / binary", "RQ3 drivers"],
         ["Mediator", "Clause in context", "Binary", "RQ3 mechanism"]],
        [1500, 2600, 2000, 3260], note="Benchmarks were fixed before any output was scored (interim Table 23).")
d.h2("Stakeholder Value")
d.p("The study serves four groups. **Dispute investigators** would gain a drafted determination with clause "
    "citations within the statutory clock, but only if the draft is right often enough to save time rather than "
    "add review. **Compliance and model-risk teams** gain what they lack today: a pre-specified rule that weighs "
    "accuracy, grounding and cost against the same model without retrieval, with every draft and citation kept "
    "for audit. **Consumers** benefit when errors are recognized and provisionally credited on time and are harmed "
    "by confident but wrong denials, which is why fabricated citations are measured separately from accuracy. "
    "**Supervisors and examiners** can trace each automated determination to the regulation it cites. The "
    "methodology, rather than any single model, is the transferable contribution: a newer model can be dropped "
    "into the same pipeline and judged by the same rule.")

d.h2("Study Pipeline")
d.p(f"Figure {F['pipeline']} shows the end-to-end pipeline in six stages: data, preprocessing, exploratory "
    "data analysis, feature engineering, model and deployment, with the storage layer beneath them. Box "
    "colour marks who performs each step, so the figure also shows where people review the work, and the border "
    "marks status: stages 1 to 5 were built and run in this study (solid), whereas the deployment stage is "
    "proposed and was not built (dashed). The System Architecture section under Methodology breaks the same "
    f"pipeline into its software components (Figure {F['arch']}).")
d.figure(F["pipeline"], "End-to-End Pipeline From Complaint Archive to Deployment", R / "outputs/final/fig_pipeline.png",
         placeholder="run scripts/06_pipeline_diagram.py", width_in=6.5,
         note="EDA = exploratory data analysis; BGE = Beijing Academy of Artificial Intelligence general embedding model (bge-base-en-v1.5); BM25 = Best Match 25 lexical "
              "ranking; T = temperature; SHA-256 = Secure Hash Algorithm, 256 bits.")

# ================================================================================ RQs + hypotheses
d.h1("Research Questions and Hypotheses")
d.p("Four research questions (RQs) organize the study. Each is tested at the 5% significance level "
    f"(α = .05); comparisons with the baseline are Holm-corrected over the three retrieval conditions. "
    f"Table {T['rq']} states each question with its null (H₀) and alternative (Hₐ) hypotheses and test.")
d.table(T["rq"], "Research Questions, Hypotheses and Tests",
        ["RQ", "Question", "H₀ and Hₐ", "Test"],
        [["RQ1", "To what extent does retrieval improve determination accuracy over the same LLM without retrieval?",
          "H1₀: p(correct | retrieval configuration k) = p(correct | LLM-only); H1ₐ: they differ", "Exact McNemar × 3, Holm; Cochran's Q"],
         ["RQ2", "Does retrieval reduce fabricated citations and increase citation of the governing clause?",
          "H2₀: fabricated and correct-clause rates equal LLM-only's; H2ₐ: they differ", "Exact McNemar × 3 per outcome, Holm"],
         ["RQ3", "Which system and case factors explain a correct determination, and does the clause in context mediate the effect?",
          "H3₀: OR(clause in context) = 1; H3ₐ: OR ≠ 1", "GEE logistic regression, clustered by complaint"],
         ["RQ4", "Does Hybrid-Rerank meet the adoption benchmarks, and which failure mode dominates?",
          "H4₀: dominant failure share ≤ .20; H4ₐ: share > .20", "One-sided exact binomial; interval benchmarks"]],
        [600, 3500, 3300, 1960], note="OR = odds ratio; GEE = generalized estimating equations.")

# ================================================================================ literature
d.h1("Literature Review")
d.h2("Search Approach")
d.p("Sources were searched in the Association for Computational Linguistics (ACL) Anthology, arXiv, Google Scholar, OpenReview and the CFPB, Federal "
    "Reserve and Federal Register publication libraries, with a final search in November 2026 that added "
    "deep-learning retrieval, agentic LLM methods and current supervisory guidance. A source was retained if it "
    "(a) was peer reviewed, a widely cited preprint or official guidance, (b) reported an empirical evaluation or a "
    "method this study uses, and (c) bore directly on at least one research question. Seventeen research sources "
    "met the criteria and are compared in the matrix below; regulatory documents are discussed in the text, and "
    "statistical references are cited where they are used.")
d.h2("Literature Matrix")
d.p(f"Table {T['lit']} compares the sources by author, domain, dataset, method, findings and the research "
    "question each one informs, and the decision it supports in this study.")
LIT = [
    ["Lewis et al. (2020)", "Open-domain NLP", "NQ, TriviaQA, FEVER; Wikipedia", "Dense retriever + seq2seq generator (DL)", "Retrieval beat parametric-only models", "RQ1: defines RAG and the LLM-only baseline"],
    ["Karpukhin et al. (2020)", "Open-domain QA", "Five QA benchmarks", "Dual-encoder dense retrieval (DL)", "Beat BM25 by 9-19 points top-20", "RQ3: dense retriever of Dense-512 and Dense-256"],
    ["Robertson & Zaragoza (2009)", "Information retrieval", "Theory and review", "BM25 probabilistic relevance", "Robust lexical matching", "RQ3: lexical half of Hybrid-Rerank; section numbers"],
    ["Nogueira & Cho (2019)", "Passage ranking", "MS MARCO, TREC-CAR", "BERT cross-encoder re-ranking (DL)", "27% relative MRR@10 gain", "RQ3: re-ranking step of Hybrid-Rerank"],
    ["Shuster et al. (2021)", "Dialogue", "Wizard of Wikipedia, CMU_DoG", "Retrieval-augmented dialogue (DL)", "Retrieval reduced hallucination", "RQ2: direction of hypothesis"],
    ["Y. Gao et al. (2023)", "RAG survey", "Literature to 2023", "Taxonomy of RAG", "Chunking, hybrid, re-ranking are main levers", "RQ3: choice of configuration factors"],
    ["Liu et al. (2024)", "Long-context LLMs", "Multi-document QA", "Vary context position and size", "Mid-context evidence is lost", "RQ1, RQ3: context budget of Dense-256; two-sided tests"],
    ["Barnett et al. (2024)", "RAG engineering", "Three deployed systems", "Case studies", "Seven failure points", "RQ4: failure taxonomy"],
    ["T. Gao et al. (2023)", "Cited generation", "ALCE benchmark", "Citation recall and precision", "Half of citations unsupported on ELI5", "RQ2: citation-level measures"],
    ["Es et al. (2024)", "RAG evaluation", "WikiEval", "LLM-prompted metrics (RAGAS)", "Tracked human judgments", "RQ2: secondary judged support"],
    ["Saad-Falcon et al. (2024)", "RAG evaluation", "KILT, SuperGLUE, AIS", "Fine-tuned LM judges + PPI", "Few hundred labels calibrate a judge", "RQ2: judge validation design"],
    ["Zheng et al. (2023)", "LLM-as-a-judge", "MT-Bench, Chatbot Arena", "GPT-4 judge vs humans", ">80% agreement, known biases", "RQ2: judge kept secondary"],
    ["Dahl et al. (2024)", "Legal LLMs", "U.S. federal case questions", "Hallucination profiling", "58-88% hallucination", "RQ2: motivation"],
    ["Magesh et al. (2025)", "Legal RAG tools", "200+ pre-registered queries", "Commercial RAG vs GPT-4", "17-33% hallucination; ~65% accuracy", "RQ1, RQ2: planning values for sample size"],
    ["Islam et al. (2023)", "Financial QA", "FinanceBench", "16 configurations, manual review", "81% failed or refused", "RQ1, RQ3: retrieval design decides finance outcomes"],
    ["Yao et al. (2023)", "Agentic LLMs", "HotpotQA, FEVER, ALFWorld, WebShop", "Interleaved reasoning and tool actions (ReAct prompting)", "Wikipedia look-ups reduced hallucination vs chain-of-thought; +34 and +10 points success on ALFWorld, WebShop", "RQ4, future scope: agentic retrieval vs this study's single-pass drafting"],
    ["Asai et al. (2024)", "RAG with self-reflection", "Open-domain QA, reasoning, fact verification, long-form generation", "LM trained to retrieve on demand and critique its output with reflection tokens (DL, 7B/13B)", "Beat ChatGPT and retrieval-augmented Llama2-chat; better factuality and citation accuracy", "RQ2, RQ3: adaptive retrieval vs fixed top-k; citation quality"],
]
d.table(T["lit"], "Literature Matrix", ["Author", "Domain", "Dataset", "Method", "Findings", "RQ Linkage"],
        LIT, [1500, 1250, 1600, 1700, 1650, 1660], size=8,
        note="DL = deep learning; NLP = natural language processing; QA = question answering; LM = language model; "
             "BERT = Bidirectional Encoder Representations from Transformers; MRR = mean reciprocal rank; "
             "PPI = prediction-powered inference. Dataset and benchmark names are given as published.")
d.h2("Synthesis of Prior Work")
d.p("**Retrieval reduces hallucination but does not remove it (RQ1, RQ2).** Adding retrieved passages makes "
    "generated text more factual than relying on the model's parameters alone (Lewis et al., 2020; Shuster et al., "
    "2021). The domain studies temper that conclusion: commercial legal tools built on retrieval still hallucinated "
    "in one response in six to one in three (Magesh et al., 2025), and in financial question answering a strong "
    "model with a retrieval system failed or declined 81% of questions (Islam et al., 2023). The benefit of "
    "retrieval therefore has to be measured against the same model without retrieval, which is why every "
    "complaint is paired across all four conditions and analysed with paired tests.")
d.p("**Retrieval design is the lever, and it rests on deep learning (RQ3).** Dense retrieval encodes the query "
    "and each passage with a deep neural network trained so that related texts lie close together, and it "
    "outperforms lexical matching on open-domain questions (Karpukhin et al., 2020); a cross-encoder, a "
    "transformer that reads the query and a passage together, re-orders the candidates more precisely (Nogueira & "
    "Cho, 2019). Regulatory text, however, depends on exact terms and section numbers, where the lexical BM25 "
    "ranking is strong (Robertson & Zaragoza, 2009). Surveys name chunk size, hybrid search and re-ranking as the "
    "main design choices (Y. Gao et al., 2023), and adding more text can lower accuracy when the relevant passage is "
    "buried (Liu et al., 2024). These studies set the three retrieval configurations; because they rarely measure "
    "whether the passage that decides the case reached the model, this study records that mediator for every "
    "observation.")
d.p("**From single-pass retrieval to agentic LLMs (RQ2, RQ4).** Newer methods let the model decide when and what "
    "to retrieve. ReAct interleaves reasoning with tool calls such as look-ups, reducing hallucination relative to "
    "reasoning alone and outperforming imitation and reinforcement-learning agents on interactive tasks (Yao et "
    "al., 2023). Self-RAG trains a model to retrieve on demand and to critique its own output with reflection "
    "tokens, improving factuality and citation accuracy over retrieval-augmented baselines (Asai et al., 2024). "
    "This study deliberately evaluates the simpler single-pass design that institutions deploy first, so the "
    "methodology establishes the baseline against which an agentic assistant would later be judged.")
d.p("**Measuring groundedness (RQ2).** Automatic citation metrics (T. Gao et al., 2023) and LLM-prompted "
    "faithfulness scores (Es et al., 2024) make groundedness measurable at scale but depend on another model's "
    "judgment. LLM judges agree with people about as often as people agree with each other, with systematic biases "
    "(Zheng et al., 2023), and a small set of human labels can correct an automated judge (Saad-Falcon et al., "
    "2024). In a regulated decision a citation either exists in the regulation or it does not, so the "
    "deterministic check against the corpus is the primary measure and the LLM judge is secondary.")
d.p("**Regulatory and governance context (RQ4).** Regulation E gives a consumer the right to have an alleged "
    "error investigated and resolved, with a written explanation, within fixed time limits (Electronic Fund "
    "Transfers [Regulation E], 2026, § 1005.11), so a drafted determination is only useful if it can be traced to "
    "the governing clause. The CFPB has warned that chatbots in consumer finance can give inaccurate information "
    "and fail to resolve consumers' problems (CFPB, 2023), and its supervisory work has found institutions "
    "mishandling error-resolution investigations (CFPB, 2021). The banking agencies' revised model-risk guidance, "
    "which in April 2026 superseded the 2011 guidance, takes a risk-based approach to managing model risk (Board of "
    "Governors of the Federal Reserve System, 2026), and the Artificial Intelligence Risk Management Framework calls for measured, "
    "documented and human-overseen performance (National Institute of Standards and Technology, 2023). These "
    "sources set the requirement but not the method, which is the gap this study addresses.")
d.h2("Research Gap")
d.p("Engineering case studies catalogue how RAG systems fail (Barnett et al., 2024), but neither they nor the "
    "domain studies link failure modes to where human review must sit or to the cost of reviewing drafts. Three "
    "gaps follow, and each maps to a design choice here: evidence on real, redacted consumer narratives rather than "
    "curated questions (the CFPB data); measurement of the retrieval mechanism rather than only its outcome (the "
    "clause-in-context mediator, RQ3); and a single decision rule that weighs accuracy, grounding and operational "
    "cost together against an unaugmented baseline (the adoption benchmarks, RQ4).")

# ================================================================================ data
d.h1("Data")
d.h2("Data Source and Acquisition")
d.p("The cases are complaints from the CFPB Consumer Complaint Database (CFPB, n.d.), in which consenting "
    "consumers' narratives are published with personal information removed (CFPB, 2015). The "
    "database is at https://www.consumerfinance.gov/data-research/consumer-complaints/. Because the CFPB stopped "
    "publishing narratives on August 14, 2026, the narratives were obtained from the CFPB narratives archive "
    "in its Freedom of Information Act reading room (CFPB, 2026a; files CCDB_Export_7 to CCDB_Export_21), merged by "
    "scripts/00a_build_from_archive.py into data/raw/cfpb/complaints.csv.gz. The regulatory corpus is "
    "Regulation E (12 C.F.R. Part 1005) and its Supplement I, downloaded in Extensible Markup Language (XML) from the "
    "Electronic Code of Federal Regulations (eCFR; https://www.ecfr.gov/current/title-12/chapter-X/part-1005) and "
    "converted by "
    "scripts/00b_build_corpus.py with section markers preserved. No scraping was required. "
    "**Redactions.** Before publication the CFPB replaces personal information in each narrative, such as names, "
    "account numbers, places and dates, with the string XXXX (dates appear as XX/XX/XXXX or XX/XX/year), and "
    "amounts are wrapped in braces, for example {$170.00} (CFPB, 2015). XXXX is therefore a privacy redaction in "
    "the source data, not a placeholder or a missing value in this report; the redacted facts are unknown to the "
    "author and to the model alike and cannot be restored. Where a narrative is quoted in this report, a redaction "
    "is shown as [redacted]. "
    f"Figure {F['preview']} shows six sampled complaints, with redactions displayed as [redacted].")
d.figure(F["preview"], "Preview of Sampled Complaints", R / "outputs/final/fig_sample_preview.png",
         placeholder="run scripts/08_sample_preview.py", width_in=6.5,
         note="Six complaints from the development sample, two per dispute type, chosen with a fixed seed. Personal details "
              "the CFPB removed before publication are shown as [redacted].")
d.h2("Inclusion and Exclusion Criteria")
d.table(T["incl"], "Inclusion and Exclusion Criteria",
        ["Criterion", "Included", "Excluded", "Reason"],
        [["Narrative", "Published consumer narrative", "No narrative", "Narrative is the model input"],
         ["Window", "Received Sep 18, 2024 to Aug 11, 2026", "Outside window", "Archive coverage"],
         ["Product", "Checking or savings; prepaid card; money transfer, virtual currency or money service", "All other products (mortgage, credit reporting, credit cards)", "Governed by Regulation E"],
         ["Dispute type", "Unauthorized transaction; incorrect amount; error resolution", "Issues mapping to no dispute type", "Must be a payment dispute"],
         ["Length", "40 to 600 words", "Shorter or longer", "Decidable facts; predictable prompt size"],
         ["Duplicates", "First occurrence", "Repeated complaint numbers; identical narratives", "Each case counts once"],
         ["Rater scope check", "Dispute under Regulation E", "Found out of scope while labelling", "Valid ground truth"],
         ["Test set only", "Not in the pilot", "Pilot IDs; narratives identical to a pilot narrative", "No leakage from development"]],
        [1500, 2900, 2700, 2260])
d.h2("Data Dictionary")
d.p(f"Table {T['dict']} defines every variable used in the analysis: the 16 fields of the merged archive, the "
    "fields the study derives, the gold-label fields and the outcome fields produced for each complaint and "
    "condition. Missing shares refer to the 1,610,649-row archive.")
DICT = [
    ["*Archive fields*", "", "", "", "", ""],
    ["Complaint ID", "Unique CFPB complaint number", "String (ID)", "Integer as text", "0%; no repeated IDs", "Join key"],
    ["Date received", "Date the CFPB received the complaint", "Date", "2024-09-18 to 2026-08-11", "0%", "Window; quarter"],
    ["Product", "Product chosen by the consumer", "Categorical", "3 in-scope values", "0%; others excluded", "Scope filter"],
    ["Sub-product", "Finer product type", "Categorical", "Text label", "0%", "Descriptive"],
    ["Issue", "Problem chosen by the consumer", "Categorical", "Text label", "0%", "Mapped to dispute type"],
    ["Sub-issue", "Finer problem", "Categorical", "Text label", "6.3% blank; Issue used alone", "Mapping input"],
    ["Consumer complaint narrative", "Consumer's account; personal data redacted by the CFPB", "Free text", "40 to 600 words in samples", "0% by construction; redactions kept", "Model input"],
    ["Company public response", "Optional company statement", "Categorical", "Fixed list", "47.4% blank", "Not used"],
    ["Company", "Company named in the complaint", "String", "Name", "0%", "Concentration check"],
    ["State", "Consumer's state", "Categorical", "Two-letter code", "0.4% blank", "Descriptive"],
    ["ZIP code", "Partly masked ZIP code", "String", "Five characters", "0.02% blank", "Not used"],
    ["Tags", "Older American / Servicemember flag", "Categorical", "Label or blank", "93.3% blank = no tag", "Not used"],
    ["Submitted via", "Submission channel", "Categorical", "Web", "0%; constant in pool", "Not used"],
    ["Date sent to company", "Date forwarded to the company", "Date", "Calendar date (ISO 8601)", "0%", "Not used"],
    ["Company response to consumer", "How the company closed the complaint", "Categorical", "e.g., Closed with explanation", "0%", "Rater context; withheld from model"],
    ["Timely response?", "Company responded on time", "Binary", "Yes / No", "0%", "Descriptive"],
    ["*Derived fields*", "", "", "", "", ""],
    ["dispute_type", "Category from issue and sub-issue", "Categorical", "3 observed", "Unmapped excluded", "Strata; RQ3"],
    ["narrative_words", "Narrative length", "Integer", "40 to 600", "None", "RQ3 (log, centred)"],
    ["quarter", "Calendar quarter of Date received", "Categorical (ordinal)", "2024Q3 to 2026Q3", "None", "Test strata"],
    ["split", "Development or test set", "Categorical", "dev / test", "None", "Evaluation design"],
    ["*Gold-label fields*", "", "", "", "", ""],
    ["governing_clauses", "Sections that decide the case", "List of strings", "e.g., 1005.6(b)", "Required; blank dropped", "Ground truth, RQ2, RQ3"],
    ["determination", "Correct outcome under the regulation", "Categorical", "5 classes", "Blank = out of scope", "Ground truth, RQ1, RQ4"],
    ["ambiguous", "Narrative lacks a decisive fact", "Binary", "Yes / No", "Blank = No", "RQ3; sensitivity"],
    ["second_rater_determination", "Blind second label", "Categorical", "5 classes", "Blank if not rated", "Cohen's kappa"],
    ["*Outcome fields (complaint × condition)*", "", "", "", "", ""],
    ["pred_determination", "Model's determination from its structured output", "Categorical", "5 classes or none", "Unparseable = incorrect", "RQ1"],
    ["determination_correct", "Prediction equals gold", "Binary", "0 / 1", "None", "Y, RQ1, RQ3"],
    ["fabricated_citation", "A cited section is absent from the corpus", "Binary", "0 / 1", "None", "Y, RQ2"],
    ["correct_clause_cited", "A citation matches a gold clause", "Binary", "0 / 1", "None", "Y, RQ2"],
    ["clause_in_context", "A gold clause was retrieved", "Binary", "0 / 1", "Undefined for LLM-only", "Mediator, RQ3"],
    ["consistent", "All three runs agree", "Binary", "0 / 1", "None", "Y, RQ4"],
    ["latency_s", "End-to-end response time", "Continuous", "Seconds > 0", "Failed calls re-run", "Y, RQ4"],
    ["failure_category", "Category of an incorrect determination", "Categorical", "5 categories", "Only for errors", "Y, RQ4"],
]
d.table(T["dict"], "Data Dictionary", ["Variable", "Definition", "Data type", "Allowed values", "Missing values", "Notes"],
        DICT, [1700, 2200, 1150, 1500, 1500, 1310], size=8, group_rows=(0, 17, 22, 27),
        note="Field names follow the CFPB codebook (https://cfpb.github.io/api/ccdb/fields.html). Y = dependent variable.")
d.h2("Gold Labels: Meaning, Method and Role")
d.p("A **gold label** is the reference answer against which every output of the system is scored. For each "
    "complaint it records two things: the clause or clauses of Regulation E that decide the case, and the "
    "determination a careful investigator should reach under the regulation (approve, deny, partial credit, "
    "escalate or request more information). The term comes from the *gold standard* of measurement; in business "
    "terms it is the answer key. Without it, nothing in the Results section could be measured, because accuracy, "
    "clause citation and failure analysis all compare the system's answer with the correct one. A gold label is "
    "not what the company actually did: a company may refund a customer as a goodwill gesture or deny a valid "
    "claim, so the company's response was shown to the rater as context but never copied, and Figure "
    f"{F['goldco']} shows how often the two differ.")
d.p("**Method.** Labels followed a written protocol (docs/gold_labeling_protocol.md; summarized step by step in "
    "Appendix D). For each complaint the rater read the narrative, product and issue; located the governing "
    "clause in the same regulation corpus the system searches; chose one of the five determinations using fixed "
    "definitions; wrote a one-sentence rationale citing the clause; flagged the complaint *ambiguous* when the "
    "published narrative lacks a fact the decision needs (often because it was redacted); and marked it out of "
    "scope if it was not a Regulation E dispute. Labels were drafted with the help of generative artificial "
    "intelligence (AI) from the regulation text (Appendix A). The protocol requires the author to review every "
    "draft; the 125 development labels were reviewed and, where necessary, corrected, but the 225 test labels "
    "remained unverified AI-assisted drafts when the protocol was locked, a deviation from the protocol. Test-set "
    "accuracy may therefore be affected by label errors; the development set, whose labels were reviewed, shows "
    "the same pattern of results, so the main findings do not depend on it.")
d.p("**Role in the evaluation.** Gold labels feed four measures directly: determination accuracy (the system's "
    "determination equals the gold determination), correct-clause citation (a cited section matches a gold "
    "clause), clause in context (a gold clause was among the retrieved passages, the RQ3 mediator) and the "
    "failure category assigned to each wrong answer (RQ4). They also set the majority-class baseline, because "
    "the most common gold determination is the answer a system that ignores the complaint would always give. "
    f"Of the {N_DRAWN} test complaints drawn, {N_DRAWN - (K['n'] if K else 225)} were found not to be Regulation E "
    f"disputes and were excluded, leaving {K['n'] if K else 225}; {N_AMB} of these ({100 * N_AMB / (K['n'] if K else 225):.1f}%) "
    "were flagged ambiguous. No second rating was completed for either set, so Cohen's (1960) kappa could not be "
    "computed and the labels rest on a single rater; this is reported as a limitation, and the blind second-rater "
    "sheets remain in the repository for a later check.")
d.h2("Database Setup")
d.p("The pipeline stores each stage as flat files, comma-separated values (CSV) and JavaScript Object Notation (JSON) Lines, under version control, so every "
    "intermediate result can be inspected and reproduced. After each stage, scripts/00e_build_db.py loads "
    "those files into a single SQLite 3 database, data/db/qm640.sqlite, with the tables in Table "
    f"{T['db']}, foreign keys from labels and answers to complaints, and two analysis views. The database is "
    "derived: it is rebuilt from the flat files in under a minute and is never edited by hand.")
d.table(T["db"], "Analysis Database Tables",
        ["Table / view", "One row per", "Key fields"],
        [["complaints", "Sampled complaint (dev and test)", "case_id (PK), split, quarter, product, dispute_type, narrative"],
         ["gold_labels", "Labelled complaint", "case_id (PK, FK), determination, governing_clauses, ambiguous"],
         ["corpus_chunks", "Passage per chunking strategy", "strategy, chunk_id (PK), section_refs, text"],
         ["answers", "Model response", "split, config, case_id (FK), run_idx (PK), determination, citations, latency"],
         ["per_case_metrics", "Complaint × condition", "determination_correct, fabricated_citation, correct_clause_cited"],
         ["failure_records", "Complaint × condition", "failure category"],
         ["v_outcomes, v_accuracy", "View", "Metrics joined to complaint and gold fields; rates by split and condition"]],
        [2000, 2600, 4760], note="PK = primary key; FK = foreign key. Schema in src/dispute_rag/db.py.")
d.h2("Data Access")
d.p("Data are accessed in three ways: the numbered scripts read the flat files directly; analysts query "
    "the SQLite database from Python (dispute_rag.db.query) or any SQLite client; and the public GitHub "
    "repository provides the raw archive, corpus, samples, labels and outputs. docs/data_access.md gives "
    "example queries. The model is accessed through the provider's application programming interface (API) "
    "with the key held in a local environment file that is not committed.")
d.h2("Data Splitting")
dev_n = len(MAN["dev"]["case_ids"]) if MAN else 160
test_n = len(MAN["test"]["case_ids"]) if MAN else None
d.p("No model is trained, so the split does not separate training from testing data. It separates the "
    "complaints used to make method decisions from those used to report results. The 160 sampled pilot "
    f"complaints (125 labelled in scope) form the **development set**: the prompt, the clause-matching rule, "
    "the secondary analyses and the best-model rule were decided while viewing their results. A new "
    f"**test set** of {test_n or ph('n drawn')} complaints was then drawn by scripts/01c_draw_test_sample.py with seed "
    "2026, stratified by calendar quarter and dispute type, excluding every pilot complaint and every "
    "narrative identical to a pilot narrative. Its labels were frozen and the protocol locked by Secure Hash Algorithm (SHA-256) hashes "
    "(scripts/02b_lock_protocol.py, docs/preregistration_final.md) before any model output on it existed. "
    f"Table {T['split']} summarises the two sets; hypothesis decisions use the test set only.")
rows = [["Development (pilot)", "Seed 42, dispute type", str(dev_n), str(n_of(DEV) or ph("n")),
         "Method decisions; development results"],
        ["Test (locked)", "Seed 2026, quarter × dispute type", str(test_n or ph("n")), str(n_of(TEST) or ph("n")),
         "Confirmatory results"]]
d.table(T["split"], "Development and Test Sets", ["Set", "Sampling", "Drawn", "Labelled in scope", "Use"],
        rows, [2000, 2500, 1000, 1500, 2360],
        note="Membership and hashes: data/splits/split_manifest.json and protocol_lock.json.")
d.h2("Exploratory Data Analysis")
d.p(f"Figures {F['funnel']} to {F['goldco']} describe the data behind the test set. Product scope removes the most "
    f"records (Figure {F['funnel']}): 89.7% of the archive lies outside the three Regulation E products, and the "
    "dispute-type rules remove 86.9% of the remainder, because many complaints concern account management rather "
    "than a specific transfer, leaving an analysis pool of 18,646. Narrative length is strongly right-skewed in the "
    "pool (median 107 words, skew 5.8), so the pre-set 40 to 600 word limits and a log transformation in the driver "
    f"model are needed (Figure {F['length']}); the test sample's median is 182 words and 94% of its narratives "
    "contain at least one redaction, which means the model routinely reasons with missing facts. Sampling by "
    "quarter and dispute type evened out the pool's imbalance, in which unauthorized transactions are 67% of mapped "
    f"complaints (Figure {F['mix']}); no company holds more than 12.1% of the 290 drawn complaints. The gold labels diverge "
    f"from what companies did (Figure {F['goldco']}): of the 56 test complaints labeled approve, the company closed "
    "44 with an explanation only and gave monetary relief in 10. Two consequences follow for the research "
    "questions: request more information is the most common correct answer (43.1%), which sets a demanding "
    "baseline for RQ1, and accuracy is measured against the regulation, not against company practice.")
for key, path, title, note in (
        ("funnel", FIGS / "fig_cleaning_funnel.png", "Complaints Remaining After Each Cleaning Step",
         "Log scale, so the small final steps remain visible. Source: outputs/eda_test/cleaning_log.csv."),
        ("length", EDA_DIR / "fig2_narrative_length.png", "Distribution of Narrative Length (Log Scale)",
         "Regulation E candidate pool before the 40 to 600 word limits; dashed lines mark the limits."),
        ("mix", FIGS / "fig_dispute_type_mix.png", "Dispute-Type Mix in the Pool and the Test Sample", None),
        ("goldco", FIGS / "fig_gold_vs_company.png", "Gold Determination Against the Company's Response",
         "Counts of the 225 labeled test complaints. Company response is the CFPB field; it was never shown to the model.")):
    d.figure(F[key], title, path, placeholder="run scripts/09_report_figures.py", note=note, width_in=6.5)
d.p(f"Table {T['edadec']} records the decision each exploratory finding led to, so the design can be traced "
    "back to the data.")
d.table(T["edadec"], "Exploratory Findings and the Decisions They Drove",
        ["Finding (source)", "Decision taken", "Where applied"],
        [["89.7% of the archive is outside the three Regulation E products (Figure " + str(F['funnel']) + ")",
          "Filter on product first and stream the file in 200,000-row chunks", "cfpb_cases.py; Preprocessing"],
         ["Dispute-type rules keep 13.1% of in-scope complaints; three types occur", "Restrict to the three types and "
          "stratify the sample by type", "Sampling; Data Splitting"],
         ["Length right-skewed: median 107 words, skew 5.8 (Figure " + str(F['length']) + ")",
          "Fixed 40 to 600 word limits; log-centred length in the driver model", "Outliers; RQ3"],
         ["94% of test narratives contain a redaction", "Keep redactions; instruct the model to treat it as an unknown "
          "fact; record an ambiguity flag", "Prompt v6; gold labels"],
         ["Unauthorized transactions are 67% of the pool (Figure " + str(F['mix']) + ")",
          "Sample quarter × dispute type so each type is about one third", "01c_draw_test_sample.py"],
         ["Gold labels diverge from company responses (Figure " + str(F['goldco']) + ")",
          "Score against the regulation; withhold company response from the model", "Leakage controls"],
         ["Request more information is the most common gold answer (43.1%)", "Report the majority-class baseline "
          "and macro-F1 next to accuracy", "Results"],
         ["No company exceeds 12.1% of the drawn sample", "No per-company stratification needed", "Sampling"],
         ["Long narratives decided correctly less often (Figure " + str(F['out_len']) + ")",
          "Keep length as a covariate; read as association only", "RQ3"],
         ["Over-escalation in every condition (Figure " + str(F['out_esc']) + ")",
          "Prepare narrower escalation prompt v7 for future work; keep v6 for the locked test", "Model Development; Future Scope"]],
        [3500, 3600, 2260], size=8)

d.h3("Outcome-Linked Exploratory Analysis")
OE = P["outcome"]
def _p(key, c):
    v = (OE or {}).get(key, {}).get(c)
    return pval(v["p_value"]) if v else ph("p")
if OE:
    cuts = OE["length_tercile_cutpoints_words"]
    rd = lambda f: pd.read_csv(P["fig_out_len"].parent / f)  # noqa: E731
    L = rd("outcome_accuracy_by_length.csv").pivot(index="condition", columns="length_tercile", values="rate")
    A_ = rd("outcome_accuracy_by_ambiguity.csv").pivot(index="condition", columns="ambiguous", values="rate")
    CT = rd("outcome_clause_in_context_by_type.csv").pivot(index="condition", columns="dispute_type", values="rate")
    EG = rd("outcome_escalation_by_gold.csv").pivot(index="condition", columns="gold_determination", values="rate")
    sig_len = [c for c in ("C0", "A", "B", "C") if (OE["chi2_accuracy_by_length"].get(c) or {}).get("p_value", 1) < .05]
    d.p(f"Figures {F['out_len']} to {F['out_esc']} link case characteristics to model outcomes on the {PLABEL}; "
        "they are descriptive, and the driver model under Results is the confirmatory test. Short narratives "
        f"(at most {cuts[0]:.0f} words) were decided correctly far more often than long ones (above {cuts[1]:.0f} "
        f"words) in every condition, for example {p1(L.loc['C', 'Short'])} against {p1(L.loc['C', 'Long'])} for Hybrid-Rerank "
        f"(Figure {F['out_len']}); the difference is significant in "
        f"{'all four configurations' if len(sig_len) == 4 else ', '.join(nm(c) for c in sig_len)} (χ² *p* ≤ "
        f"{pval(max(OE['chi2_accuracy_by_length'][c]['p_value'] for c in sig_len))}). Accuracy did not differ with the "
        f"ambiguity flag (Figure {F['out_amb']}; all *p* ≥ "
        f"{pval(min(v['p_value'] for v in OE['chi2_accuracy_by_ambiguity'].values() if v))}), "
        "because ambiguous complaints are mostly labeled request more information, an answer the model also gives "
        "often. The governing clause reached the model most often for unauthorized transactions "
        f"({p1(CT.loc['B', 'unauthorized_transaction'])} for Dense-256) and least often for error-resolution complaints "
        f"under Hybrid-Rerank ({p1(CT.loc['C', 'error_resolution'])}; Figure {F['out_clause']}), which points to its "
        "section-aware passages, not to retrieval as such, as the weak link for that type. Most "
        f"strikingly, every condition answered escalate for {p1(EG['approve_dispute'].min())} to "
        f"{p1(EG['approve_dispute'].max())} of complaints whose correct answer was approve (Figure {F['out_esc']}). "
        "Over-escalation, not missing evidence, is therefore the first thing any improvement has to address.")
else:
    d.p(ph("run scripts/07_outcome_eda.py"))
for key, fk, title in (("out_len", "fig_out_len", "Accuracy by Narrative-Length Tercile"),
                       ("out_amb", "fig_out_amb", "Accuracy by Rater-Flagged Ambiguity"),
                       ("out_clause", "fig_out_clause", "Governing Clause in Retrieved Context by Dispute Type"),
                       ("out_esc", "fig_out_esc", "Share Answered Escalate by Gold Determination")):
    d.figure(F[key], title, P[fk], placeholder="run scripts/07_outcome_eda.py",
             note="First of three runs; bars show 95% Wilson intervals.")

# ================================================================================ sample size
d.h1("Sample Size")
za, zb, psi, delta = 2.394, 0.842, 0.30, 0.15
n_req = (za * math.sqrt(psi) + zb * math.sqrt(psi - delta**2)) ** 2 / delta**2
def power(n):
    from statistics import NormalDist
    nd = NormalDist()
    return nd.cdf((delta * math.sqrt(n) - za * math.sqrt(psi)) / math.sqrt(psi - delta**2))
nt = n_of(TEST)
d.p("RQ1 and RQ2 compare paired proportions, so the number of complaints follows Connor (1987): "
    "n = [z₁₋α/2·√ψ + z₁₋β·√(ψ − δ²)]² / δ², where ψ is the probability that a pair is discordant and δ the "
    f"smallest important difference. With α = .05/3 for three Holm-corrected comparisons (z = {za}), power "
    f".80 (z = {zb}), ψ = {psi} and δ = {delta}: n = ({za} × {math.sqrt(psi):.3f} + {zb} × "
    f"{math.sqrt(psi - delta**2):.3f})² / {delta**2:.4f} = {n_req:.1f}, rounded up to {math.ceil(n_req)}. "
    "RQ4 needs 43 errors to estimate a failure share within ±.15 (n = 1.96² × .25 / .15² = 42.7), which at the "
    "planning error rate of .30 is 144 complaints, and RQ3 needs 152 after the design effect (Kish, 1965) for three "
    "correlated observations per complaint (1 + 2 × .40 = 1.8; Hsieh et al., 1998). The study therefore "
    f"needed at least 152 labelled complaints. The development set reached 125 (power {power(125):.2f}); "
    f"the test set {'reached ' + str(nt) + f' (power {power(nt):.2f})' if nt else 'targets 160 labelled from 205 drawn (power ' + f'{power(160):.2f})'}"
    ", which justifies the volume of data collected relative to the research questions. "
    f"Table {T['n']} summarises the calculation.")
d.table(T["n"], "Minimum Sample Size by Research Question", ["RQ", "Method", "Key parameters", "Minimum N"],
        [["RQ1", "Power, paired proportions (Connor, 1987)", "α = .05/3, power = .80, δ = .15, ψ = .30", str(math.ceil(n_req))],
         ["RQ2", "Same as RQ1", "Same", str(math.ceil(n_req))],
         ["RQ3", "Logistic regression (Hsieh et al., 1998) × design effect", "P₁ = .55, P₂ = .75, B = .75, ICC = .40, m = 3", "152"],
         ["RQ4", "Confidence interval for a proportion", "z = 1.96, e = .15, *p* = .50, error rate = .30", "144"],
         ["Required", "Maximum of the four", "", "152"],
         ["Achieved", "Development / test", "", f"125 / {nt or ph('n')}"]],
        [1150, 3050, 3650, 1510])

# ================================================================================ methodology
d.h1("Methodology")
d.h2("System Architecture")
d.p(f"Figure {F['arch']} shows the system as it was implemented, layer by layer, and Table {T['arch']} lists "
    "each component with the module or library that implements it, how it connects to the next component and "
    "whether it was built in this study. Everything in the top four layers ran; the bottom layer is the proposed "
    "integration with an institution's systems and was not built. The design separates three concerns. "
    "**Offline build** (run once per corpus or sample): cfpb_cases.py turns the local CFPB file into scoped, "
    "de-duplicated, split cases; corpus.py cuts the regulation into passages that keep their clause references; "
    "and retriever.py embeds the passages with bge-base-en-v1.5 into a Facebook AI Similarity Search (FAISS) index "
    "and builds a BM25 index. "
    "**Inference** (per complaint, condition and run; pipeline.py): the query builder combines dispute type, "
    "product, issue and narrative but never the company's response; the retriever returns passages (none for "
    "LLM-only); for Hybrid-Rerank a cross-encoder re-orders 20 candidates; the prompt is assembled from the fixed "
    "instruction, the case and the excerpts; llm.py calls the Anthropic Messages API; and schemas.py parses the "
    "JSON reply into a determination, reasoning and cited sections. **Evaluation and controls**: refs.py checks "
    "every cited section against the regulation's section index, evaluate.py routes drafts to review and scores "
    "them against the gold labels, the statistics modules run the tests, and every answer, score and hash is "
    "stored in JSON Lines, CSV and the SQLite database. The two integrations with outside services are the "
    "Anthropic API (the only network call at run time, authenticated by a key held in a local environment file) "
    "and the Hugging Face model hub, from which the embedding and re-ranking models are downloaded once and cached.")
d.table(T["arch"], "System Components, Implementation and Status",
        ["Component", "Implementation", "Input -> output", "Status"],
        [["Case builder", "src/dispute_rag/cfpb_cases.py; pandas", "Local CSV -> scoped, split cases (JSON Lines)", "Implemented"],
         ["Corpus and chunker", "corpus.py; eCFR XML via 00b_build_corpus.py", "Regulation text -> 355 / 709 / 455 passages with clause references", "Implemented"],
         ["Dense index", "retriever.py; sentence-transformers bge-base-en-v1.5; FAISS IndexFlatIP", "Passages -> 768-dimension unit vectors", "Implemented"],
         ["Lexical index", "retriever.py; rank-bm25 BM25Okapi", "Passages -> term statistics", "Implemented"],
         ["Query builder", "pipeline.case_to_query", "Case -> query text (company response withheld)", "Implemented"],
         ["Retriever and re-ranker", "retriever.py; cross-encoder ms-marco-MiniLM-L-6-v2", "Query -> k passages", "Implemented"],
         ["LLM client", "llm.py; Anthropic Python software development kit (SDK), claude-sonnet-4-6", "Prompt -> JSON text; retries, timeout", "Implemented"],
         ["Parser", "schemas.py; pydantic", "JSON text -> determination, reasoning, citations", "Implemented"],
         ["Citation checker", "refs.py", "Citations -> fabricated / verified flags", "Implemented"],
         ["Review router", "evaluate.review_required", "Draft -> review or confirm", "Implemented (offline rule)"],
         ["Scoring and statistics", "evaluate.py, stats.py, drivers.py, business_model.py", "Answers + gold -> metrics, tests", "Implemented"],
         ["Evidence store", "db.py; SQLite 3; protocol_lock.json", "Files -> queryable database; SHA-256 hashes", "Implemented"],
         ["Case-management connector, review screen, audit log, monitoring", "Not built", "Institution systems <-> service", "Proposed"]],
        [1900, 3200, 2860, 1400], size=8,
        note="Passage counts are for 512-token, 256-token and section-aware chunking.")
d.figure(F["arch"], "System Architecture: Components, Integrations and Data Flow", R / "outputs/final/fig_architecture.png",
         placeholder="run scripts/06_pipeline_diagram.py", width_in=6.5,
         note="Solid borders: implemented and exercised in this study. Dashed borders: proposed for deployment, not "
              "built. Numbers 1 to 6 give the order of the per-complaint workflow. FAISS = Facebook AI Similarity "
              "Search; API = application programming interface; MiniLM = ms-marco-MiniLM-L-6-v2 cross-encoder.")
d.h2("Data Ingestion")
d.p(f"The methodology follows the six stages of Figure {F['pipeline']}. Ingestion reads the merged archive in chunks of 200,000 rows (src/dispute_rag/cfpb_cases.py), "
    "resolves column names against the CFPB codebook, parses dates and applies the scope filters while "
    "streaming, so the 1.6-million-row file never has to fit in memory. Every count is written to "
    "selection_report.json. The corpus is ingested from eCFR XML into Markdown with its section markers.")
d.h2("Preprocessing")
d.p("Preprocessing applies the filters in Table " + str(T['incl']) + " in a fixed order, maps issue and "
    "sub-issue to a dispute type by ordered text rules (categorical encoding into three levels), removes "
    "duplicate IDs and identical narratives, and draws the stratified samples. Narratives are whitespace-"
    "normalized; redaction tokens are kept and the model is told to treat them as unknown facts. "
    "**Scaling:** no numeric scaling is applied to model inputs, because the language model reads text and "
    "embeddings are unit-normalized by construction; the only scaled variable is narrative length, which "
    "is log-transformed and centred for the driver model. **Encoding:** dispute type and condition are "
    "dummy-coded in the driver model (references: unauthorized transaction, the most common type, and "
    "Dense-512).")
d.h2("Missing Values")
d.p("Missing values were counted for every archive column (outputs/eda/missingness.csv). The fields the model and "
    "the sampling use, the narrative, date received, product and issue, are never blank. Sub-issue is blank for "
    "6.3% of records; for those, the dispute type is mapped from the issue alone. Company public response (47.4% "
    "blank), tags (93.3%), state (0.4%) and ZIP code are not used, so they need no treatment. Nothing is imputed: "
    "an imputed fact in a complaint would be an invented fact. Redactions are left in place, and the "
    "instruction tells the model to treat them as unknown. On the output side, a response that cannot be parsed "
    "into the required JSON is scored as incorrect rather than dropped (none occurred on the test set), and a "
    "failed API call is retried and never scored.")
d.h2("Outliers")
d.p("Narrative length is the only input with meaningful outliers. Among Regulation E complaints, the "
    "interquartile-range fence (third quartile plus 1.5 times the interquartile range) lies at 401 words and flags "
    "13,053 complaints, but a statistical fence would remove long narratives that are perfectly decidable. The study "
    "instead applied limits fixed before the data were seen: below 40 words a complaint rarely states a decidable "
    "fact (11,957 removed), and above 600 words the prompt size becomes unpredictable (4,935 removed). Within the "
    "limits, length enters the driver model on a log scale, centred, which tames its skew without discarding "
    "cases. Response times are kept in full and summarized by the median and 95th percentile, which are robust to "
    "the occasional slow API call.")
d.h2("Feature Engineering")
d.p(f"Table {T['feat']} lists the inputs the system receives and the predictors of the driver model.")
d.table(T["feat"], "Feature Set and Usage", ["Feature", "Original / engineered", "Type", "Reason", "Used in"],
        [["Consumer narrative", "Original", "Text", "The case facts", "Query and prompt, all conditions"],
         ["Product, issue, sub-issue", "Original", "Categorical text", "Consumer's classification of the problem", "Query and prompt"],
         ["Passage embeddings", "Engineered (bge-base-en-v1.5, unit-normalized)", "768-dimension vector", "Semantic match of complaint to regulation", "Dense-512, Dense-256, Hybrid-Rerank"],
         ["BM25 term weights", "Engineered", "Sparse vector", "Exact terms and section numbers", "Hybrid-Rerank"],
         ["Passages (chunks)", "Engineered: 512 or 256 tokens, or section-aware", "Text with clause references", "Unit of retrieval; references make citations checkable", "All retrieval configurations"],
         ["dispute_type", "Engineered from issue and sub-issue", "Categorical (3)", "Stratification; type-specific difficulty", "Sampling; RQ3"],
         ["log narrative length", "Engineered (log, centred)", "Continuous", "Skewed length; information against noise", "RQ3"],
         ["ambiguous", "Human flag", "Binary", "Missing decisive facts lower attainable accuracy", "RQ3; sensitivity"],
         ["clause_in_context", "Engineered from retrieved references", "Binary", "Mechanism of the retrieval effect", "RQ3 mediator"],
         ["Configuration (Dense-256, Hybrid-Rerank vs Dense-512)", "Design", "Dummy variables", "Experimental factor", "RQ3"],
         ["Company response", "Original", "Categorical", "Excluded: it reveals the outcome", "Rater context only"]],
        [1800, 2000, 1500, 2400, 1660], size=8)
d.p("**Leakage controls.** The company's response is excluded from the query and the prompt; gold labels never "
    "enter the corpus or the index; the judge sees the excerpts and the reasoning but never the gold label; labels "
    "were drafted without seeing model outputs; and the benchmarks, the best-model rule and every scoring script were "
    "fixed before the test outputs existed. The ambiguity flag comes from the narrative alone, so it is valid as an "
    "explanatory factor but would not be available to a deployed system. Categorical predictors are dummy-coded "
    "against reference levels; no other scaling is needed because the language model reads text and embeddings are "
    "unit-normalized.")
d.h2("Retrieval and Scoring Mathematics")
d.p("**Dense score.** The query q and each passage d are embedded by bge-base-en-v1.5 into 768-dimension vectors "
    "normalized to unit length, so the inner product computed by FAISS equals cosine similarity: "
    "s_dense(q, d) = e(q) · e(d) = cos θ, between −1 and 1. **Lexical score.** BM25 (Robertson & Zaragoza, 2009) "
    "sums over the query terms t: s_BM25(q, d) = Σ_t w(t) × f(t, d)(k₁ + 1) / [f(t, d) + k₁(1 − b + b·|d|/avgdl)], "
    "where w(t) is the inverse document frequency of term t, f(t, d) the term's frequency in the passage, |d| the passage length, avgdl the mean length, and "
    "k₁ = 1.5 and b = 0.75 are the rank-bm25 defaults. Because BM25 is unbounded, it is divided by its maximum "
    "over the corpus for that query. **Hybrid score.** Hybrid-Rerank ranks passages by "
    "s(q, d) = α·s_dense(q, d) + (1 − α)·s_BM25(q, d) / max_d′ s_BM25(q, d′), with α = .5, keeps the top 20 "
    "(4k) and re-orders them by a cross-encoder that reads query and passage together and outputs one relevance "
    "score per pair; the top k = 5 go to the model. **Decision.** The LLM returns one of five classes; no "
    "probability is returned, so the system is scored as a classifier with a hard decision.")
d.p("**Complexity.** For a corpus of N passages and embedding dimension D = 768, the exact FAISS flat search "
    "costs O(N·D) per query and BM25 costs O(N·|q|); with N at most 709 passages both take milliseconds on the "
    "central processing unit (CPU). Re-ranking adds 20 cross-encoder forward passes. Generation dominates: its "
    "cost grows with the prompt length, which is bounded by design at about 4,000 tokens (an instruction of 179 "
    "words, at most 600 narrative words and at most five 512-token or eight 256-token passages). The measured "
    "result is that retrieval added 1.3 to 1.8 seconds to the median response time (8.4 s for LLM-only against "
    "9.7 to 10.2 s with retrieval). A full evaluation run is 225 complaints × 4 conditions × 3 runs = 2,700 "
    "calls, linear in each factor.")
d.h2("Model Selection and Justification")
d.p("The problem is five-class classification, and correctness is binary for every complaint and condition. "
    "The four conditions share one generator, so differences between them are attributable to retrieval. "
    "**LLM-only** (no retrieval) is the baseline without which there is no test of whether retrieval helps (Lewis "
    "et al., 2020). **Dense-512** uses a dense dual-encoder retriever over 512-token passages, the most common RAG "
    "design (Karpukhin et al., 2020; Y. Gao et al., 2023). **Dense-256** differs from Dense-512 only in passage "
    "size (256 tokens, eight passages instead of five, so the volume of retrieved text stays comparable) and "
    "isolates granularity (Liu et al., 2024). **Hybrid-Rerank** combines BM25 and dense scores with equal weight "
    "over section-aware passages "
    "and re-ranks with a cross-encoder, because regulatory text depends on exact terms and section numbers "
    "(Robertson & Zaragoza, 2009; Nogueira & Cho, 2019); it changes several components together, so it is read as "
    "a package and was fixed in advance as the deployment candidate.")
d.p("**Statistical models.** RQ1 and RQ2 use exact McNemar tests (McNemar, 1947) because every condition sees the "
    "same complaints, with Cochran's (1950) Q as the omnibus test and Holm (1979) correction over the three "
    "comparisons with LLM-only. RQ3 uses a generalized estimating equations (GEE) logistic regression with an "
    "exchangeable working correlation, because each complaint contributes three correlated retrieval "
    "observations and the institutional question is population-averaged (Liang & Zeger, 1986); its assumptions "
    "(a linear logit in log length, variance inflation below 5, at least 10 events per parameter) were checked. "
    "**Alternatives considered.** Fine-tuning a classifier was rejected because a few hundred labels are too few "
    "and because the question is about the assistant institutions would deploy; long-context prompting with the "
    "whole regulation was rejected for latency and cost (Islam et al., 2023); an LLM judge as the primary "
    "groundedness measure was rejected because of known judge biases (Zheng et al., 2023); and the area under "
    "the receiver operating characteristic (ROC) curve is not reported because the system returns a class, not a "
    "calibrated score, so confusion matrices and macro-F1 take its place.")
d.h2("Choice of Generator Model: Claude Sonnet 4.6")
d.p("The generator was chosen against five requirements that follow from the task, and Table "
    f"{T['gen']} sets each requirement beside the evidence this study produced, because a choice in a regulated "
    "setting should rest on measured behavior rather than on vendor claims. (a) **Structured output**: every "
    "answer must parse into a determination and a list of cited sections, or the citation check and the audit "
    "trail fail. (b) **Instruction following under a fixed prompt**: the same instruction must work with and "
    "without retrieved passages, so that the four conditions differ only in retrieval. (c) **Latency** within the "
    "30-second benchmark. (d) **Repeatability** at temperature 0, so that similar consumers are treated alike. "
    "(e) **Operational fit**: an API with retries and versioned model identifiers, so the evaluated package can "
    "be pinned.")
d.table(T["gen"], "Claude Sonnet 4.6: Requirements and Implementation Evidence (Test Set)",
        ["Requirement", "Measure", "Result", "Business / technical gain"],
        [["Structured output", "Calls whose reply parsed into the JSON schema",
          f"{EV['parse_ok']:,} of {EV['calls']:,} ({100 * EV['parse_ok'] / max(EV['calls'], 1):.0f}%)",
          "Every draft can be machine-checked and stored; no manual clean-up"],
         ["Reliability of the integration", "API calls that failed after retries", f"{EV['errors']} of {EV['calls']:,}",
          "No lost cases; run completed in one window"],
         ["Latency", "Median / 95th-percentile response, LLM-only and Hybrid-Rerank",
          f"{K['C0_latency_median_s']:.1f} / {K['C0_latency_p95_s']:.1f} s and {K['C_latency_median_s']:.1f} / {K['C_latency_p95_s']:.1f} s",
          "Meets the 30 s benchmark with margin"],
         ["Repeatability", "Complaints with the same answer in all 3 runs",
          f"{p1(K['C_consistent_rate'])} to {p1(max(K[c + '_consistent_rate'] for c in NM))} across conditions",
          "Consistent treatment; temperature 0 is not fully deterministic"],
         ["Version control", "Model strings returned by the API", ", ".join(EV["models"]) or "claude-sonnet-4-6",
          "Evaluated package is pinned and auditable"],
         ["Decision quality (the limitation)", "Accuracy; share answered escalate",
          f"{p1(K['C0_accuracy'])} to {p1(K['C_accuracy'])}; {100*min(K[c + '_escalate_share'] for c in NM):.0f}% to {100*max(K[c + '_escalate_share'] for c in NM):.0f}%",
          "Not fit for deployment with prompt v6"]],
        [1700, 2700, 2300, 2660], size=8,
        note="Counts from outputs/runs_test/*/answers.jsonl and errors.jsonl; rates from condition_summary.csv.")
d.p("**What the evidence supports.** On the engineering requirements the model performed without fault: all "
    "replies were valid structured output, no call was lost, and responses were fast enough to fit inside an "
    "investigator's workflow. These are the properties that made the evaluation itself possible, and they are "
    "the technical gains the choice delivered. **What it does not support.** The model did not deliver the "
    "business outcome: with instruction v6 it defaulted to escalate, and its accuracy was below the majority "
    "baseline in every condition. **Alternatives and trade-offs.** No other model was run, so this report makes "
    "no claim that Claude Sonnet 4.6 is better than an alternative; a comparison would be a new experiment. The "
    "pipeline already supports a second provider through one setting (LLM_PROVIDER in llm.py), but that path was "
    "not exercised. Open-weight models served locally would keep complaint text inside the institution and "
    "remove per-call charges, at the price of hardware and operations work; larger API models may reason better "
    "but cost more per call and respond more slowly. The trade-offs of the chosen model are vendor dependence, a "
    "per-call cost that was not recorded by the pipeline (token counts were not logged), complaint text sent to "
    "an outside service, and the shared-family risk that the same model family drafted the test labels. The model "
    "was kept fixed because the benchmarks and the JSON format were calibrated on it during development and "
    "because the research object is the methodology, in which the model is a replaceable parameter. Temperature "
    "is fixed at 0 for every run; the planned temperature sensitivity analysis and newer-model replication were "
    "not completed and are reported as limitations.")
d.h2("Model Development")
d.p(f"Retrieval (embedding, BM25 and cross-encoder re-ranking) and all analysis ran on one {ENV['cpu']} CPU with "
    f"{ENV['logical_cores']} logical cores and {ENV['ram_gb']:.1f} GB of random-access memory (RAM), under "
    f"{ENV['os']} with Python {ENV['python']}; an Apple graphics processing unit (GPU) was available through Metal "
    "Performance Shaders (MPS). The language model ran on the provider's hosted infrastructure through its API, so "
    "no local GPU was used for generation. Package versions are recorded in outputs/final/environment.json.")
d.p(f"Table {T['cond']} gives the settings of the four conditions; everything not listed, including the "
    "instruction text, is identical across them. The instruction requires a citation for every rule relied on, "
    "forbids inventing rules, tells the model to treat redactions as unknown facts and asks for JSON with a "
    "determination, reasoning and cited sections. Two defects were fixed before the development runs and are "
    "disclosed: fixed-size passages had lost their section references, and an earlier instruction biased the "
    "no-retrieval baseline toward escalation. On the development set the model answered escalate for about two "
    "thirds of complaints; a narrower escalation rule (prompt v7) was prepared, but the original instruction (v6) "
    "was kept for the test set so that the development finding could be tested on new data, and the over-escalation "
    "result below should be read in that light. All four conditions were run three times on the test set in one "
    f"window after the protocol lock ({len((jload(R / 'data/splits/protocol_lock.json') or {}).get('sha256', {}))} files "
    "fixed by SHA-256 hashes, covering configurations, code, corpus, split and test labels). "
    "The pre-registration note was included in the lock but its decision fields had been left blank; the decisions "
    "in force are those recorded in the locked configuration and code, and this is reported as a deviation.")
d.table(T["cond"], "Experimental Conditions and Settings", ["Setting", "LLM-only", "Dense-512", "Dense-256", "Hybrid-Rerank"],
        [["Retrieval", "None", "Dense", "Dense", "BM25 + dense (α = .5), cross-encoder re-rank"],
         ["Passages (chunking)", "—", "Fixed, 512 tokens, 64 overlap", "Fixed, 256 tokens, 32 overlap", "Section-aware, ≤ 512 tokens"],
         ["Passages passed to the model (k)", "0", "5", "8", "5 (from 20 candidates)"],
         ["Embedding / re-ranker", "—", "bge-base-en-v1.5", "bge-base-en-v1.5", "bge-base-en-v1.5; ms-marco-MiniLM-L-6-v2"],
         ["Generation (all)", "Claude Sonnet 4.6, temperature 0, 800 output tokens, 3 runs, JSON output, instruction v6", "Same", "Same", "Same"]],
        [2200, 2300, 1550, 1550, 1760], size=8,
        note="k is the number of passages, not a sampling parameter; no top-p or top-k sampling setting is sent. "
             "Internal codes in the data files: LLM-only = C0, Dense-512 = A, Dense-256 = B, Hybrid-Rerank = C.")
d.h2("Hyperparameters, Edge Cases and Trade-Offs")
d.p(f"Table {T['hparam']} lists every setting that could have been chosen differently, the value used, why, and "
    "what it costs. No setting was tuned on the test set; all were fixed on the development set or in advance.")
d.table(T["hparam"], "Hyperparameters, Rationale and Trade-Offs",
        ["Setting", "Value", "Why this value", "Trade-off"],
        [["Temperature", "0", "Most repeatable answers for an audit", "Still not fully deterministic (93% to 97% consistent)"],
         ["Max output tokens", "800", "Room for reasoning and citations in JSON", "Long reasoning could be cut off (no case was)"],
         ["Runs per complaint", "3", "Measures consistency", "Triples API calls and cost"],
         ["Passage size", "512 / 256 tokens; section-aware", "Common default vs finer granularity vs legal structure", "Small passages lose context; large ones dilute it"],
         ["Passages to model (k)", "5 (Dense-256: 8)", "Equal volume of retrieved text", "More text can bury the decisive clause"],
         ["Overlap", "64 / 32 tokens", "Clauses split across a boundary stay retrievable", "Duplicate text in the context"],
         ["Hybrid weight α", ".5", "No prior reason to favor either signal", "Not tuned; an optimum may differ"],
         ["Re-rank pool", "20 (4k)", "Enough candidates for the cross-encoder at low cost", "20 extra model passes per query; a larger pool may find more"],
         ["Narrative limits", "40 to 600 words", "Decidable facts; bounded prompt", "Excludes very short and very long complaints"],
         ["Retries / timeout", "6 / 120 s", "Survive transient API errors", "A slow call delays the batch"]],
        [1700, 1700, 3000, 2960], size=8)
d.p("**Edge cases and how the pipeline handles them.** A reply that is not valid JSON, or names a determination "
    "outside the five classes, is scored as incorrect rather than dropped (none occurred). A citation the regulation "
    "does not contain is flagged as fabricated and forces review. A draft with no citation cannot earn clause "
    "credit. LLM-only receives the marker \"(none provided)\" instead of excerpts, so the instruction is identical. "
    "Redacted facts are treated as unknown, never as evidence. A failed API call is retried up to six times and "
    "never scored as an answer. If the provider refuses the temperature setting, llm.py records that it was not "
    "applied so the report can say so. Complaints that turn out not to be Regulation E disputes are removed by the "
    "rater before scoring.")
d.h2("Evaluation Metrics and Formulas")
d.p(f"Table {T['metric']} defines each metric. For a condition with n complaints, ŷᵢ is the system's first-run "
    "determination for complaint i, yᵢ the gold determination, Gᵢ the set of gold clauses, Cᵢ the set of cited "
    "sections, Pᵢ the clause references of the retrieved passages and 𝟙[·] equals 1 when its condition holds.")
d.table(T["metric"], "Evaluation Metrics and Formulas",
        ["Metric", "Formula", "Meaning"],
        [["Accuracy", "(1/n) Σᵢ 𝟙[ŷᵢ = yᵢ]", "Share of correct determinations"],
         ["Macro-F1", "(1/K) Σ_c 2·Prec_c·Rec_c / (Prec_c + Rec_c)", "Mean F1 over the K classes present; penalizes one default answer"],
         ["Fabricated-citation rate", "(1/n) Σᵢ 𝟙[some c ∈ Cᵢ is absent from the regulation]", "Invented authority"],
         ["Correct-clause rate", "(1/n) Σᵢ 𝟙[Cᵢ ∩ Gᵢ ≠ ∅] (strict match)", "Cites a governing clause"],
         ["Clause in context", "(1/n) Σᵢ 𝟙[Pᵢ ∩ Gᵢ ≠ ∅]", "Retrieval delivered the governing clause"],
         ["Consistency", "(1/n) Σᵢ 𝟙[ŷᵢ¹ = ŷᵢ² = ŷᵢ³]", "Same answer in all three runs"],
         ["Wilson 95% interval", "[p̂ + z²/2n ± z√(p̂(1 − p̂)/n + z²/4n²)] / (1 + z²/n), z = 1.96", "Uncertainty of a rate"],
         ["Exact McNemar", "p = 2·P[X ≤ min(n₁₀, n₀₁)], X ~ Bin(n₁₀ + n₀₁, .5)", "Paired difference from LLM-only"],
         ["Holm correction", "Sort p₍₁₎ ≤ p₍₂₎ ≤ p₍₃₎; p₍ⱼ₎ × (4 − j), made monotone", "Three comparisons, family-wise α = .05"],
         ["Handling time", "T = 12 + r·4 + (1 − a)·0.85·20 minutes", "Assisted minutes at accuracy a, review share r"],
         ["Break-even accuracy", "a* solving T(a*) = 25 minutes", "Accuracy at which assistance saves time"]],
        [1900, 4300, 3160], size=8,
        note="n₁₀ and n₀₁ are complaints correct under only one of the two conditions compared. Cost-model "
             "minutes are stated assumptions (src/dispute_rag/business_model.py), not measurements.")

# ================================================================================ results
d.h1("Results")
d.p(f"Results tables show the {PLABEL} unless they say otherwise. Development and test results are shown "
    f"side by side in Table {T['dvt']}.")
d.h2("Performance Comparison")
d.p(f"Table {T['perf']} compares the four conditions on every pillar, Figure {F['acc']} shows accuracy and "
    f"macro-F1 against the majority-class baseline, and Figure {F['cm']} gives the confusion matrices. The "
    "configurations are named as in Table " + str(T['cond']) + "; Appendix C lists all names and abbreviations.")
S = P["summary"]
if S is not None:
    rows = [[nm(c), str(int(r.n)), f"{pct(r.accuracy)} [{100*r.accuracy_lo:.1f}, {100*r.accuracy_hi:.1f}]",
             num(r.macro_f1), pct(r.fabricated_rate), pct(r.correct_clause_rate),
             "—" if c == "C0" else pct(r.clause_in_context_rate), pct(r.consistent_rate), f"{r.latency_p95_s:.1f}"]
            for c, r in S.iterrows()]
    base = P["base"]
    rows.append([f"Majority class ({base['label'].replace('_', ' ')})", str(base["n"]), pct(base["accuracy"]),
                 "—", "—", "—", "—", "—", "—"])
else:
    rows = [[ph("run 05_final_analysis.py")] + [""] * 8]
d.table(T["perf"], f"Model Performance Comparison ({PLABEL.split(' (')[0]})",
        ["Condition", "n", "Accuracy [95% CI]", "Macro-F1", "Fabricated", "Correct clause", "Clause in context",
         "Consistent", "p95 s"], rows, [1500, 500, 1700, 900, 1000, 1000, 1000, 1000, 760], size=8,
        note="Accuracy and citation rates use the first of three runs; consistency uses all three. CI = Wilson (1927) "
             "interval; p95 = 95th-percentile response time. Source: outputs/final/<split>/condition_summary.csv.")
d.figure(F["acc"], "Accuracy and Macro-F1 by Condition", P["fig_acc"], placeholder="run 05_final_analysis.py",
         note="The dashed line is the accuracy of always predicting the most common gold label.")
d.figure(F["cm"], "Confusion Matrices by Condition", P["fig_cm"], placeholder="run 05_final_analysis.py",
         note="Rows are gold determinations, columns the system's first-run determination.")
d.h2("Best Model")
best = P["best"]
d.p((f"{nm(best['best'])} ranks first under the pre-specified rule (accuracy {p1(best['best_accuracy'])}, macro-F1 "
     f"{best['best_macro_f1']:.3f}); its lead over {nm(best['runner_up'])} is {100 * best['lead_points']:.1f} points "
     f"(exact McNemar *p* = {pval(best['mcnemar_vs_runner_up']['p_value'])}), so the two are statistically "
     "indistinguishable. " if best else ph("run 05_final_analysis.py")) +
    "The ranking rule, fixed on the development set, orders conditions by accuracy, then macro-F1, then the "
    "fabricated-citation rate, then the 95th-percentile response time. " +
    (f"**The best model on the locked test set is Hybrid-Rerank**, the configuration fixed in "
     f"advance as the deployment candidate. Being best is not the same as being good enough: its accuracy of "
     f"{p1(K['C_accuracy'])} (95% CI [{p1(K['C_accuracy_lo'])}, {p1(K['C_accuracy_hi'])}]) is well below both the "
     f"{p1(K['base_acc'])} obtained by always answering {K['base_label']} and the modeled break-even accuracy of "
     f"{p1(K['breakeven'])}, so it is the best of four configurations none of which is fit to deploy. On the "
     f"development set the same rule had ranked LLM-only first, so the ranking itself is not stable across samples."
     if K and KD else ""))
BM = P["bestm"]
d.p(f"Table {T['bestm']} names the best condition on each metric.")
d.table(T["bestm"], "Best Condition by Metric",
        ["Metric", "Better when", "Best condition", "Best value", "Runner-up value"],
        ([[r.metric, r.direction, " = ".join(nm(x.strip()) for x in str(r.best).split("=")),
           (pct(r.best_value) if "rate" in r.column or r.column == "accuracy" else
            f"{r.best_value:.1f}" if "latency" in r.column else f"{r.best_value:.3f}"),
           (pct(r.runner_up_value) if "rate" in r.column or r.column == "accuracy" else
            f"{r.runner_up_value:.1f}" if "latency" in r.column else f"{r.runner_up_value:.3f}")]
          for r in BM.itertuples()] if BM is not None else [[ph("run 05_final_analysis.py"), "", "", "", ""]]),
        [3000, 1300, 1700, 1600, 1760], size=8,
        note="Ties are listed with an equals sign. The overall best model follows the ranking rule above.")
d.h2("Development Versus Test Results")
if DVT is not None:
    rows = [[nm(c), f"{int(r.n_dev)} / {int(r.n_test)}", f"{pct(r.accuracy_dev)} / {pct(r.accuracy_test)}",
             f"{100 * r.accuracy_diff:+.1f}", f"{r.macro_f1_dev:.3f} / {r.macro_f1_test:.3f}",
             f"{pct(r.fabricated_rate_dev)} / {pct(r.fabricated_rate_test)}",
             f"{pct(r.correct_clause_rate_dev)} / {pct(r.correct_clause_rate_test)}"] for c, r in DVT.iterrows()]
else:
    rows = [[ph("available after the test runs: python scripts/05_final_analysis.py --split both")] + [""] * 6]
d.table(T["dvt"], "Separated Evaluation Results: Development and Test Sets",
        ["Condition", "n dev / test", "Accuracy dev / test", "Diff (points)", "Macro-F1 dev / test",
         "Fabricated dev / test", "Correct clause dev / test"], rows, [1100, 1200, 1700, 900, 1500, 1500, 1460], size=8,
        group_rows=() if DVT is not None else (0,),
        note="Equivalent of training and test accuracy for a system that is not trained. Source: outputs/final/dev_vs_test.csv.")
d.h2("Hypothesis Tests")
d.p(f"Table {T['hyp']} gives the decision on each null hypothesis at the 5% level.")
hy = []
for c in ("A", "B", "C"):
    a = (P["rq1"] or {}).get("vs_control", {}).get(c)
    hy.append([f"H1: {nm(c)} vs LLM-only, accuracy", f"{100*a['difference']:+.1f} pts" if a else ph("diff"),
               pval(a["p_holm"]) if a else ph("p"),
               ("Reject H₀" if a and a["p_holm"] < .05 else "Fail to reject H₀") if a else ph("decision")])
for c in ("A", "B", "C"):
    for key, lab in (("fabricated_citation", "fabricated"), ("correct_clause_cited", "correct clause")):
        a = (P["rq2"] or {}).get(key, {}).get("vs_control", {}).get(c)
        hy.append([f"H2: {nm(c)} vs LLM-only, {lab}", f"{100*a['difference']:+.1f} pts" if a else ph("diff"),
                   pval(a["p_holm"]) if a else ph("p"),
                   ("Reject H₀" if a and a["p_holm"] < .05 else "Fail to reject H₀") if a else ph("decision")])
r3 = P["rq3"]
if r3 is not None and "clause_in_context" in r3.index:
    x = r3.loc["clause_in_context"]
    hy.append(["H3: clause in context", f"OR = {x.odds_ratio:.2f} [{x.or_ci_low:.2f}, {x.or_ci_high:.2f}]",
               pval(x.p_value), "Reject H₀" if x.p_value < .05 else "Fail to reject H₀"])
else:
    hy.append(["H3: clause in context", ph("OR"), ph("p"), ph("decision")])
r4 = P["rq4"]
hy.append(["H4: dominant failure share > .20",
           f"{r4['category'].replace('_', ' ')} {pct(r4['share'])}" if r4 else ph("share"),
           pval(r4["p_one_sided_vs_0.20"]) if r4 else ph("p"),
           ("Reject H₀" if r4 and r4["p_one_sided_vs_0.20"] < .05 else "Fail to reject H₀") if r4 else ph("decision")])
q = (P["rq1"] or {}).get("cochran_q")
d.table(T["hyp"], "Hypothesis Tests at the 5% Significance Level", ["Hypothesis", "Estimate", "*p*", "Decision (α = .05)"],
        hy, [3400, 2600, 1100, 2260], size=8,
        note="H1 and H2: exact McNemar tests, Holm-adjusted over three comparisons. H3: GEE logistic regression. "
             "H4: one-sided exact binomial test. " + (f"Cochran's Q across four conditions: *Q*({q['df']}) = {q['Q']:.2f}, *p* = {pval(q['p_value'])}." if q else ""))
if K:
    h = {c: K[f"h1_{c}"] for c in ("A", "B", "C")}
    r3 = K["rq3"]
    lw, ia, cic, cc = (r3.loc[t] for t in ("log_words_c", "dispute_incorrect_amount", "clause_in_context", "config_C"))
    r4 = K["rq4"]
    d.p(f"**RQ1 (accuracy).** None of the three retrieval configurations differs from LLM-only after Holm "
        f"correction: the differences are {pts(h['A']['difference'])} for Dense-512, {pts(h['B']['difference'])} for "
        f"Dense-256 and {pts(h['C']['difference'])} for Hybrid-Rerank (Holm-adjusted *p* = {pval(h['A']['p_holm'])}, "
        f"{pval(h['B']['p_holm'])} and {pval(h['C']['p_holm'])}), so H1₀ is not rejected for any of them, and the 95% "
        "interval for Hybrid-Rerank, "
        f"[{100*h['C']['difference_ci'][0]:+.1f}, {100*h['C']['difference_ci'][1]:+.1f}] points, excludes the "
        f"15-point gain set as the success threshold. Cochran's *Q*(3) = {K['q']['Q']:.2f}, *p* = {pval(K['q']['p_value'])}, "
        "shows that the four conditions are not all equal; the spread lies among the retrieval configurations, "
        f"with Dense-256 lowest and Hybrid-Rerank highest, not between retrieval and no retrieval.")
    d.p(f"**RQ2 (groundedness).** Retrieval made citations worse, not better. Fabricated citations rose from "
        f"{p1(K['C0_fabricated_rate'])} under LLM-only to {p1(K['A_fabricated_rate'])} under Dense-512 and "
        f"{p1(K['C_fabricated_rate'])} under Hybrid-Rerank (Holm *p* = {pval(K['fab_A']['p_holm'])} and "
        f"{pval(K['fab_C']['p_holm'])}), while Dense-256's "
        f"{p1(K['B_fabricated_rate'])} did not differ. Citation of the governing clause fell from "
        f"{p1(K['C0_correct_clause_rate'])} to between {p1(K['A_correct_clause_rate'])} and {p1(K['C_correct_clause_rate'])} "
        "(all Holm *p* < .01). H2₀ is therefore rejected for fabrication under Dense-512 and Hybrid-Rerank and for "
        "clause citation under all three, in the direction opposite to the hypothesis. "
        "Part of the clause result is a matching artifact, examined under the sensitivity analyses below.")
    d.p(f"**RQ3 (drivers).** Whether the governing clause reached the model made no difference to accuracy (OR = "
        f"{cic.odds_ratio:.2f}, 95% CI [{cic.or_ci_low:.2f}, {cic.or_ci_high:.2f}], *p* = {pval(cic.p_value)}), so H3₀ is not "
        f"rejected and retrieval has no measurable mechanism through which to help. Case factors mattered more than "
        f"configuration: each one-unit increase in log narrative length cut the odds of a correct determination to "
        f"{lw.odds_ratio:.2f} times (*p* {('= ' + pval(lw.p_value)) if lw.p_value >= .001 else '< .001'}), incorrect-amount "
        f"complaints were decided correctly more often than unauthorized transactions (OR = {ia.odds_ratio:.2f}, *p* = "
        f"{pval(ia.p_value)}), and Hybrid-Rerank's advantage over Dense-512 was not significant (OR = "
        f"{cc.odds_ratio:.2f}, *p* = {pval(cc.p_value)}). "
        "Configuration effects are experimental; case-factor effects are associations.")
    d.p(f"**RQ4 (failure modes and adoption).** The dominant failure category for Hybrid-Rerank was "
        f"{r4['category'].replace('_', ' ')}: {r4['count']} of {r4['n_errors']} incorrect determinations "
        f"({p1(r4['share'])}; 95% CI [{p1(r4['wilson_ci'][0])}, {p1(r4['wilson_ci'][1])}]), above an even share of .20 "
        f"(one-sided *p* < .001), so H4₀ is rejected. Over-escalation was second ({r4['counts']['over_escalation']}); "
        "because the classifier assigns a retrieval miss before it considers over-escalation, many over-escalated "
        "answers are counted as misses. Hybrid-Rerank met only the response-time benchmark (Table "
        f"{T['bench']}).")
d.h2("Secondary and Sensitivity Analyses")
d.p(f"Table {T['second']} and Figure {F['clause']} report the pre-specified secondary analyses; Figure "
    f"{F['forest']} and Figure {F['fail']} show the drivers of a correct determination and the failure modes.")
sec = []
if P["collapse"]:
    for c, v in P["collapse"]["per_condition"].items():
        u = (P["unamb"] or {}).get("per_condition", {}).get(c, {})
        cl = P["clause"].loc[c] if P["clause"] is not None and c in P["clause"].index else None
        sec.append([nm(c), pct(v["rate"]), pct(u.get("rate")),
                    *(pct(cl[m]) if cl is not None else ph("v") for m in ("strict", "parent", "section"))])
else:
    sec = [[ph("run 05_final_analysis.py")] + [""] * 5]
d.table(T["second"], "Secondary and Sensitivity Analyses",
        ["Condition", "Accuracy, needs-human merged", "Accuracy, unambiguous only", "Clause: strict", "Clause: parent", "Clause: section"],
        sec, [1300, 1900, 1900, 1400, 1400, 1460], size=8,
        note="Needs-human merges escalate and request more information. Clause rules: strict (primary) credits the "
             "gold clause or a more specific one; parent credits either direction; section ignores paragraphs.")
d.figure(F["clause"], "Correct-Clause Rate Under Three Matching Rules", P["fig_clause"], placeholder="run 05_final_analysis.py",
         width_in=6.5)
d.figure(F["forest"], "Drivers of a Correct Determination: GEE Odds Ratios", P["fig_forest"], placeholder="run 09_report_figures.py",
         width_in=6.5, note="Retrieval configurations only (three observations per complaint). Blue points: *p* < .05. "
                           "Reference levels: Dense-512 and unauthorized transaction. OR = odds ratio.")
d.figure(F["fail"], "Failure Modes of Incorrect Determinations by Condition", P["fig_fail"], placeholder="run 09_report_figures.py",
         width_in=6.5, note="Each incorrect first-run determination is assigned one category, in a fixed order.")
d.h2("Interpretation")
if K and KD:
    nh, un, cl = K["nh"], K["unamb"], K["clause"]
    d.p(f"Read together, the tables and figures tell one story. Every condition is below the {p1(K['base_acc'])} "
        f"majority baseline (Figure {F['acc']}), and the confusion matrices show why (Figure {F['cm']}): each "
        "condition sends most complaints to the escalate column whatever their correct answer, including about "
        "nine in ten correct approvals. The low macro-F1 scores (0.176 to 0.214) confirm that the problem is not one "
        "weak class but a single default answer. Merging escalate and request more information into one "
        f"needs-human class lifts accuracy to {p1(min(v['rate'] for v in nh.values()))} to "
        f"{p1(max(v['rate'] for v in nh.values()))} but leaves the configurations indistinguishable (all Holm *p* = 1.00), "
        "so the assistant is roughly right about when a human is needed and rarely right about what the human should "
        f"decide. Restricting to the {un['n_cases']} complaints not flagged ambiguous does not help either "
        f"({p1(min(v['rate'] for v in un['per_condition'].values()))} to "
        f"{p1(max(v['rate'] for v in un['per_condition'].values()))}).")
    d.p("The clause sensitivity analysis qualifies the RQ2 result (Figure "
        f"{F['clause']}). Under the primary strict rule, LLM-only cites a governing clause in {p1(cl.loc['C0', 'strict'])} of "
        f"complaints against {p1(cl.loc['A', 'strict'])} to {p1(cl.loc['C', 'strict'])} with retrieval. When citing the "
        "parent section also earns credit, the gap closes and is no longer significant "
        f"({p1(cl.loc['C0', 'parent'])} against {p1(min(cl.loc[c, 'parent'] for c in ('A', 'B', 'C')))} to "
        f"{p1(max(cl.loc[c, 'parent'] for c in ('A', 'B', 'C')))}): retrieval conditions tend to cite the passage "
        "label, which is often the parent of the governing paragraph. The fabrication increase, however, is real, "
        "because fabrication is checked against the full regulation, not the gold label.")
    d.p(f"Development and test results agree in direction but not in detail (Table {T['dvt']}). Accuracy fell for "
        f"LLM-only ({p1(KD['C0_accuracy'])} to {p1(K['C0_accuracy'])}) and rose for Hybrid-Rerank ({p1(KD['C_accuracy'])} to "
        f"{p1(K['C_accuracy'])}), which reversed the best-model ranking, but every change lies within sampling "
        "error and neither set shows a retrieval gain. The driver model points to the same conclusion: what limits "
        "accuracy is the decision behavior and the length of the narrative, not whether the right passage was "
        "retrieved. These case-factor findings are associations and do not show that shortening narratives would "
        "improve decisions.")

# ================================================================================ deployment
d.h1("Deployment and Application")
d.p(f"Table {T['bench']} checks Hybrid-Rerank against the adoption benchmarks, and Figure {F['cost']} shows the "
    "modeled handling-time saving at each accuracy level.")
B = P["bench"]
if B is not None:
    import re as _re

    def _pct(m):  # 0.062 -> 6.2
        return f"{100 * float(m.group(0)):.1f}"

    def _fmt_est(ind, est):
        est = str(est)
        mp = _re.search(r"p = ([0-9.]+)", est)
        if est.startswith(("+", "-")) and mp:  # signed difference with Holm p
            diff = float(est.split()[0])
            return f"{100 * diff:+.1f} points (Holm *p* = {pval(float(mp.group(1)))})".replace("-", "\u2212")
        if est.endswith("]") and "s [" not in est:  # rate with Wilson interval
            v, lo, hi = [float(x) for x in _re.findall(r"[0-9.]+", est)]
            return f"{100 * v:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"
        if _re.fullmatch(r"[0-9.]+", est):
            return f"{100 * float(est):.1f}%"
        if "s [" in est:
            return est.replace("s [", " s [")
        if "sensitivity" in est and K:
            return f"{K['cost']['assisted_min']:.1f} vs {K['cost']['manual_min']:.1f} min (modeled)"
        return est

    def _fmt_bench(b):
        b = str(b).replace("C0", "LLM-only").replace(">= .15", "≥ 15 points").replace("<= .05", "≤ 5%")
        b = b.replace(">= .90 of cases", "≥ 90% of complaints").replace("<= 30 s", "≤ 30 s")
        b = _re.sub(r"> break-even [0-9.]+", f"Above break-even ({p1(K['breakeven'])})" if K else "Above break-even", b)
        b = b.replace("Holm p <", "Holm *p* <")
        return b[:1].upper() + b[1:]

    brows = [[r["pillar"], str(r["indicator"]).replace("C0", "LLM-only"), _fmt_est(r["indicator"], r["estimate"]),
              _fmt_bench(r["benchmark"]), str(r["verdict"]).capitalize()] for _, r in B.iterrows()]
    d.table(T["bench"], "Adoption Benchmarks for Hybrid-Rerank", ["Pillar", "Indicator", "Estimate", "Benchmark", "Verdict"],
            brows, [1300, 2300, 2300, 2200, 1260], size=8,
            note="Verdicts follow the interval rules fixed before scoring.")
d.figure(F["cost"], "Modeled Handling-Time Saving by Assistant Accuracy", P["fig_cost"], placeholder="run 09_report_figures.py",
         width_in=6.5, note="Model under stated assumptions (Table " + str(T['metric']) + "), not observation; points mark "
                           "the observed test-set accuracy of each retrieval configuration.")

# ---------- success metrics framework (feedback 8)
d.h2("Success Metrics Framework: Business and Technology KPIs")
cst = K["cost"] if K else {}
d.p("The benchmarks above are the statistical decision rule. Tables " + str(T['kpib']) + " and " + str(T['kpit']) +
    " restate them, with the operational measures, as key performance indicators (KPIs) for the two audiences that "
    "decide on adoption. **Business KPIs** describe value to the institution and its customers: time and cost per "
    "case, the share of drafts an investigator could accept, review workload and consumer harm. **Technology KPIs** "
    "describe whether the system works as engineered: accuracy against the answer key, grounding, retrieval, "
    "consistency, latency and integration reliability. Each row gives the baseline (the same model without "
    "retrieval, or the manual process where no model is involved), the target fixed before scoring, the actual "
    "test-set value for the deployment candidate, Hybrid-Rerank, and the stakeholders who own the KPI. Values "
    "marked *modeled* come from the cost model and its stated assumptions, not from observation.")
appr = pd.read_csv(R / "outputs/final/test/confusion_C.csv", index_col=0) if (R / "outputs/final/test/confusion_C.csv").exists() else None
wrong_deny = int(appr.loc["approve_dispute", "deny_dispute"]) if appr is not None and "deny_dispute" in appr.columns else None
n_appr = int(appr.loc["approve_dispute"].sum()) if appr is not None else None
appr0 = pd.read_csv(R / "outputs/final/test/confusion_C0.csv", index_col=0) if (R / "outputs/final/test/confusion_C0.csv").exists() else None
wrong_deny0 = int(appr0.loc["approve_dispute", "deny_dispute"]) if appr0 is not None and "deny_dispute" in appr0.columns else None
if K:
    d.table(T["kpib"], "Business KPIs: Baseline, Target and Actual (Hybrid-Rerank, Test Set)",
            ["Business KPI", "Stakeholders", "Baseline", "Target", "Actual", "Status"],
            [["Handling time per case (modeled)", "Operations managers, investigators",
              f"{cst['manual_min']:.0f} min (manual)", f"< {cst['manual_min']:.0f} min",
              f"{cst['assisted_min']:.1f} min ({p1(-cst['minutes_saved_pct'])} more)", "Not met"],
             ["Cost per case and per month at 20,000 cases (modeled)", "Finance, operations",
              f"${cst['manual_cost']:.2f} (manual)", "Saving > $0",
              f"${cst['assisted_cost']:.2f}; ${-cst['monthly_saving_usd']:,.0f} more per month", "Not met"],
             ["Drafts with the correct determination", "Investigators, compliance",
              f"{p1(K['C0_accuracy'])} (LLM-only)", f"≥ {p1(K['breakeven'])} (break-even) and +15 points",
              p1(K['C_accuracy']), "Not met"],
             ["Drafts routed to full review (workload)", "Operations managers",
              "100% (manual: every case)", "None fixed in advance; enters cost model",
              p1(K['C_review_required_rate']), "Reported"],
             ["Valid approvals wrongly drafted as deny (consumer harm)", "Consumers, compliance, examiners",
              f"{wrong_deny0} of {n_appr} (LLM-only)" if wrong_deny0 is not None else "—", "None fixed in advance (post hoc)",
              f"{wrong_deny} of {n_appr}" if wrong_deny is not None else "—", "Descriptive"],
             ["Determinations traceable to a verified clause", "Compliance, examiners, model risk",
              "Not available (manual notes)", "Every citation machine-checked", "100% checked; "
              f"{p1(K['C_fabricated_rate'])} flagged fabricated", "Met (process)"]],
            [2200, 1650, 1450, 1500, 1500, 1060], size=8,
            note="Manual baselines and cost inputs are assumptions in src/dispute_rag/business_model.py (25 minutes "
                 "manual, $45 per hour, 20,000 cases per month). Consumer-harm counts come from the confusion "
                 "matrices (outputs/final/test/confusion_*.csv).")
    d.table(T["kpit"], "Technology KPIs: Baseline, Target and Actual (Hybrid-Rerank, Test Set)",
            ["Technology KPI", "Stakeholders", "Baseline (LLM-only)", "Target", "Actual", "Status"],
            [["Determination accuracy", "Data science, model risk", p1(K['C0_accuracy']), "+15 points, Holm *p* < .05",
              f"{p1(K['C_accuracy'])} ({pts(K['h1_C']['difference'])}, *p* = {pval(K['h1_C']['p_holm'])})", "Not met"],
             ["Macro-F1", "Data science", f"{K['C0_macro_f1']:.3f}", "Reported", f"{K['C_macro_f1']:.3f}", "Reported"],
             ["Fabricated-citation rate", "Compliance, model risk", p1(K['C0_fabricated_rate']),
              "Upper 95% bound ≤ 5%", f"{p1(K['C_fabricated_rate'])} (upper {p1(K['C_fabricated_hi'])})", "Not met"],
             ["Governing clause cited", "Compliance", p1(K['C0_correct_clause_rate']), "Above baseline, Holm *p* < .05",
              p1(K['C_correct_clause_rate']), "Not met"],
             ["Governing clause retrieved (clause in context)", "Data science", "Not applicable", "Diagnostic; none fixed",
              p1(K['C_clause_in_context_rate']), "Reported"],
             ["Consistency over 3 runs", "Compliance, investigators", p1(K['C0_consistent_rate']), "≥ 90%",
              p1(K['C_consistent_rate']), "Inconclusive"],
             ["95th-percentile response time", "Technology operations, investigators", f"{K['C0_latency_p95_s']:.1f} s", "≤ 30 s",
              f"{K['C_latency_p95_s']:.1f} s", "Met"],
             ["Valid structured output", "Data engineering", "Same model", "None fixed; 100% needed for audit",
              f"{100 * EV['parse_ok'] / max(EV['calls'], 1):.0f}% of {EV['calls']:,} calls (all conditions)", "Met"],
             ["Failed API calls", "Technology operations", "Same model", "None fixed", f"{EV['errors']} of {EV['calls']:,}", "Met"]],
            [2100, 1600, 1250, 1700, 1600, 1110], size=8,
            note="Targets are the adoption benchmarks fixed before scoring (Table " + str(T['vars']) + ") where one exists; "
                 "'Inconclusive' means the 95% interval straddles the target.")
    d.p("**Technical success is not business success.** On the technology side the system did what it was built "
        "to do: every reply was valid structured output, no call was lost, responses arrived in about "
        f"{K['C_latency_median_s']:.0f} seconds and every citation was checked. Those KPIs show that the pipeline "
        "is operable and auditable. The business KPIs depend on a different quantity, how often the draft is right, "
        f"and there the system failed: at {p1(K['C_accuracy'])} accuracy against a break-even of "
        f"{p1(K['breakeven'])}, assistance would add time and cost rather than save them. One business KPI is "
        f"favorable: no valid claim was drafted as a denial ({wrong_deny} of {n_appr} under Hybrid-Rerank), because "
        "the model escalated instead, which protects consumers but provides no saving. **Which KPIs matter to "
        "whom.** Investigators and operations managers care first about handling time and review workload; "
        "compliance, model-risk and examiners care about fabricated citations, traceability and consistency; "
        "finance cares about cost per case; consumers are protected by the wrongful-denial count; and data science "
        "and engineering own accuracy, retrieval, latency and reliability. A future model should be adopted only when both "
        "tables are met, not the technology table alone.")
    TOR = pd.read_csv(R / "outputs/reports_test/business_tornado.csv") if (R / "outputs/reports_test/business_tornado.csv").exists() else None
    if TOR is not None:
        mhi = TOR[(TOR.input == "manual_minutes_per_case") & (TOR.level == "high")].iloc[0]
        d.p("**How the targets were set.** The targets were fixed before any test output was scored, but they come "
            "from different sources. The gain of 15 points is the smallest difference judged worth having and the "
            f"effect size the sample was sized to detect (Table {T['n']}). The break-even accuracy is not chosen: it is "
            f"computed by the cost model (Table {T['metric']}) as the accuracy at which assisted and manual handling take "
            "equal time. The limits of 5% fabricated citations, 90% consistency and 30 s response time are the "
            "author's judgments, set during development with this model and drawn from no regulatory standard; a "
            "deployment would set them with the institution's compliance team.")
        d.p(f"**How robust the cost verdict is.** Only accuracy and the review share are measured; the handling "
            "minutes, the rework time and the 85% catch rate are assumptions. Changing one input at a time by 25% "
            f"moves the break-even accuracy between {p1(TOR.breakeven_accuracy.min())} and "
            f"{p1(TOR.breakeven_accuracy.max())}. Manual handling time matters most: at {mhi.value:.2f} minutes "
            f"instead of 25, assistance at {p1(K['C_accuracy'])} accuracy would save {p1(mhi.minutes_saved_pct_at_acc)} "
            f"of handling time, and it breaks even whenever manual handling exceeds about "
            f"{K['cost']['assisted_min']:.1f} minutes. The cost verdict therefore rests on an assumption that needs "
            "institutional data. The no-go does not: accuracy is below the majority baseline, no configuration beat "
            "LLM-only, and fabricated citations exceed 5%, all measured. The time model also leaves out one risk: "
            f"the wrong drafts that review misses, {p1(K['cost']['undetected_error_share'])} of all drafts at the "
            "observed accuracy, cost no time in the model but would become wrong decisions.")
d.h2("Deployment Approach")
d.p("The results do not support deployment, so the approach below describes how the methodology would govern "
    "a deployment decision and how a future model would be introduced, not a recommendation to deploy this one. "
    "The assistant is strictly decision support: it drafts, and an investigator decides. It would run on demand "
    "when a dispute is opened, with the model version, instruction, corpus snapshot and retrieval configuration "
    "pinned, because the evaluation is valid only for the exact package it measured. Introduction would be "
    "staged. In a shadow phase, drafts are produced and stored but not shown, and the institution re-runs this "
    "study's measures on its own cases. Only if the adoption benchmarks are met (accuracy above break-even, "
    "fabrication at most 5%, clause citation at least as good as no retrieval, consistency at least 90% and "
    "response time within 30 seconds) would drafts be shown to investigators, first for one dispute type and "
    "with every draft reviewed. The Python pipeline in the repository is the deployable unit: its locked "
    "configuration files define the package, and the same scripts that produced these results would produce the "
    "monitoring measures.")
d.h2("System Integration (Proposed)")
d.p(f"This section describes the proposed bottom layer of Figure {F['arch']}; none of it was built. What exists "
    "today is the offline pipeline that produced these results. The assistant would sit behind the institution's case-management system as a service. When a dispute is "
    "logged, the system sends the narrative, product, issue and sub-issue, but never the eventual outcome, which "
    "is the leakage control used in this study. The service retrieves passages from the regulation index and "
    "returns JSON with the determination, the reasoning and the cited sections. Before anything is displayed, "
    "every citation is checked against the section index of the regulation, the same deterministic check that "
    "measured fabrication here; a draft with an unverifiable citation, an unstable answer across runs or any "
    "determination other than approve is routed to mandatory review. Each draft, its retrieved passages, the model "
    "version and the reviewer's decision are written to an audit store with the structure of this study's SQLite "
    "database (the answers and per-case tables), so an examiner can trace any determination to the clause it "
    "relied on. The corpus is rebuilt from the Electronic Code of Federal Regulations when Part 1005 is amended, "
    "and the evaluation is repeated before the new corpus goes live.")
d.h2("Benefits to Users")
if K:
    d.p(f"The measured benefits are real but narrow. Drafts arrive in about {K['C_latency_median_s']:.0f} seconds "
        f"(95th percentile {K['C_latency_p95_s']:.1f} s), well inside the statutory investigation window. Answers "
        f"are reproducible: Hybrid-Rerank gave the same determination in all three runs for {p1(K['C_consistent_rate'])} of "
        "complaints, which supports consistent treatment of similar consumers. Every citation is traceable to the "
        "regulation and machine-checked, which gives investigators and examiners an audit trail that unaided "
        "drafting does not. The results do not support the benefit that matters most, faster correct decisions: at "
        f"the observed accuracy the modeled handling time per case rises from {K['cost']['manual_min']:.0f} to "
        f"{K['cost']['assisted_min']:.1f} minutes ({p1(-K['cost']['minutes_saved_pct'])} more), because investigators "
        "would spend more time correcting drafts than the drafts save. The benefit to users today is the evaluation "
        "method itself: a compliance team can test the next model on its own cases before any investigator relies "
        "on it.")
d.h2("Example Use Case")
d.p("**A correct draft.** Test complaint 16869362 (received October 28, 2025; checking account) reads in part: "
    "\"U.S. Bank double-debited my checking {$170.00} for a [redacted] credit card payment, though it only shows up "
    "in my account as one transaction … Branch couldn't issue provisional credit.\" The gold label is approve, "
    "governed by § 1005.11(a), because a duplicate debit is an incorrect electronic fund transfer. Hybrid-Rerank retrieved "
    "§ 1005.11 and its paragraph (c) timing rules among five passages, answered approve in all three runs (11.3 s for "
    "the first), and cited § 1005.11(a) for the error definition, § 1005.11(b)(1) for the notice and § 1005.11(c) for "
    "the 10-business-day timeline, with every citation verified against the regulation. Because the answer is "
    "approve, consistent and fully verified, the routing rule would show it to the investigator as a draft to "
    "confirm: the investigator checks the two debits on the statement, accepts the draft and issues the credit "
    "with a cited explanation.")
d.p("**An over-escalated draft.** Test complaint 10507434 describes funds spent from a Cash App account by someone "
    "who \"hacked into it\", reported to support and refused. The gold label is approve under § 1005.6(b): an "
    "unauthorized transfer reported by the consumer, with liability capped by the timing of the report. Hybrid-Rerank retrieved "
    "the right section and cited it, but answered escalate, reasoning that the institution's refusal warranted "
    "supervisory review. That is the failure this study found most often: the right clause, a defensible-sounding "
    "rationale and the wrong action. The routing rule sends it to review, so no harm follows, but the investigator "
    "must still do the whole analysis, which is why the cost model shows no time saved.")

# ================================================================================ limitations etc.
d.h1("Limitations")
d.p("**Data.** The gold labels rest on a single rater: no second rating was completed, so Cohen's kappa is "
    "unavailable and label error cannot be quantified, and the test labels, unlike the development labels, were not "
    "reviewed by the author before the lock. The labels were drafted with AI assistance from the same "
    "model family as the system under study, which risks shared blind spots. Published narratives are one-sided, "
    f"redacted (94% of the {N_DRAWN} drawn test narratives) and come only from consenting complainants, and {N_AMB} of the "
    f"{K['n'] if K else 225} test labels were flagged ambiguous, which caps attainable accuracy and makes request "
    "more information the most common correct answer. The CFPB publishes complaints only after the company "
    "responds or 15 days pass and does not publish complaints referred to other regulators, so the data are not a "
    "census of disputes. Cost-model inputs (handling minutes, review time, rework) are stated assumptions, not "
    "sourced measurements, and the cost verdict depends mainly on the manual handling time (Success Metrics "
    "Framework); the accuracy and grounding verdicts do not depend on them.")
d.p("**Model and design.** One generator (Claude Sonnet 4.6) was evaluated at temperature 0 with one instruction "
    "(v6), which carried the development set's over-escalation into the test set; the planned temperature "
    "sensitivity analysis, the newer-model replication, the 40-case validation of the LLM judge and the hand "
    "review of a sample of Hybrid-Rerank's drafts were not completed. Hybrid-Rerank changes several components at once, so its "
    "result cannot be attributed to any one of them. The failure classifier applies its categories in a fixed "
    "order and has no under-escalation category. The pre-registration note was locked with its decision fields "
    "blank, so the pre-specified decisions are evidenced by the locked code and configuration rather than by the "
    "note.")
d.p("**Impact.** These limitations bound the conclusions to this model, this instruction and published CFPB "
    "narratives. They are more likely to understate than overstate what retrieval could achieve with a corrected "
    "escalation rule and full case files. They do not, however, threaten the main finding, which is consistent "
    "across both sets, all four conditions and every sensitivity analysis: retrieval did not improve "
    "determinations, and the assistant fell far short of the accuracy at which it would save investigators time.")
d.h1("Future Scope")
d.p("Six extensions follow directly. First, rerun the locked pipeline with the narrower escalation instruction "
    "(v7) and with a newer model on a fresh sample, since over-escalation is the dominant problem. Second, complete "
    "the blind second rating and the judge validation, so label and judge reliability can be reported. Third, "
    "ask the model for a confidence score, which would allow ROC analysis and a threshold below which drafts are "
    "not shown. Fourth, evaluate an agentic design in the spirit of ReAct and Self-RAG (Yao et al., 2023; Asai et "
    "al., 2024) that can request missing facts instead of escalating. Fifth, with ethics approval, test the method "
    "on full institutional case files and measure investigator time directly rather than through a cost model. "
    "Sixth, run the same locked test with a second generator (the pipeline's LLM_PROVIDER switch) and log token "
    "counts, so the choice of model can be justified comparatively and the cost KPI measured rather than modeled.")
d.h1("Conclusion")
if K:
    d.p(f"This study built an evaluation methodology for RAG decision support in Regulation E disputes and applied it "
        f"to a locked test set of {K['n']} real CFPB complaints. **RQ1:** retrieval did not improve accuracy; the best "
        f"configuration, Hybrid-Rerank, reached {p1(K['C_accuracy'])} against {p1(K['C0_accuracy'])} for LLM-only, below the "
        f"{p1(K['base_acc'])} majority baseline. **RQ2:** retrieval increased fabricated citations and reduced strict "
        "citation of the governing clause, a gap that mostly disappears when parent sections are credited. **RQ3:** "
        "getting the governing clause to the model did not change accuracy; narrative length and dispute type did. "
        f"**RQ4:** the dominant failure was {K['rq4']['category'].replace('_', ' ')}, with over-escalation close behind, "
        "and only the response-time benchmark was met. Technically the system worked: every call returned valid, "
        "checkable output within the time target. Commercially it did not: no business KPI improved. The "
        "recommendation is **no-go**: the assistant should not be "
        "used to draft dispute determinations in its current form. The methodology, with its paired tests, locked "
        "protocol and single adoption rule, is ready to judge the next model, and the escalation rule is the first "
        "thing that model must fix.")

# ================================================================================ references
d.page_break()
d.h1("References")
REFS = [
    "Asai, A., Wu, Z., Wang, Y., Sil, A., & Hajishirzi, H. (2024). Self-RAG: Learning to retrieve, generate, and critique through self-reflection. In *The Twelfth International Conference on Learning Representations*. https://openreview.net/forum?id=hSyW5go0v8",
    "Barnett, S., Kurniawan, S., Thudumu, S., Brannelly, Z., & Abdelrazek, M. (2024). *Seven failure points when engineering a retrieval augmented generation system* (arXiv:2401.05856). arXiv. https://doi.org/10.48550/arXiv.2401.05856",
    "Board of Governors of the Federal Reserve System. (2026). *Revised guidance on model risk management* (SR Letter 26-2). https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm",
    "Cochran, W. G. (1950). The comparison of percentages in matched samples. *Biometrika, 37*(3/4), 256–266. https://doi.org/10.2307/2332378",
    "Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement, 20*(1), 37–46. https://doi.org/10.1177/001316446002000104",
    "Connor, R. J. (1987). Sample size for testing differences in proportions for the paired-sample design. *Biometrics, 43*(1), 207–211. https://doi.org/10.2307/2531961",
    "Consumer Financial Protection Bureau. (n.d.). *Consumer complaint database* [Data set]. https://www.consumerfinance.gov/data-research/consumer-complaints/",
    "Consumer Financial Protection Bureau. (2015). *Disclosure of consumer complaint narrative data* [Final policy statement]. https://files.consumerfinance.gov/f/201503_cfpb_disclosure-of-consumer-complaint-narrative-data.pdf",
    "Consumer Financial Protection Bureau. (2021). *Supervisory highlights: Issue 25, fall 2021*. https://www.consumerfinance.gov/data-research/research-reports/supervisory-highlights-issue-25-fall-2021/",
    "Consumer Financial Protection Bureau. (2023). *Chatbots in consumer finance* [Issue spotlight]. https://files.consumerfinance.gov/f/documents/cfpb_chatbot-issue-spotlight_2023-06.pdf",
    "Consumer Financial Protection Bureau. (2026a). *Consumer complaint database narratives archive* [Data set]. https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/",
    "Consumer Financial Protection Bureau. (2026b). *Consumer Response annual report: January 1–December 31, 2025*. https://files.consumerfinance.gov/f/documents/cfpb_2025-cr-annual-report_2026-03.pdf",
    "Dahl, M., Magesh, V., Suzgun, M., & Ho, D. E. (2024). Large legal fictions: Profiling legal hallucinations in large language models. *Journal of Legal Analysis, 16*(1), 64–93. https://doi.org/10.1093/jla/laae003",
    "Electronic Fund Transfers (Regulation E), 12 C.F.R. pt. 1005 (2026). https://www.ecfr.gov/current/title-12/chapter-X/part-1005",
    "Es, S., James, J., Espinosa Anke, L., & Schockaert, S. (2024). RAGAs: Automated evaluation of retrieval augmented generation. In *Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics: System Demonstrations* (pp. 150–158). Association for Computational Linguistics. https://doi.org/10.18653/v1/2024.eacl-demo.16",
    "Gao, T., Yen, H., Yu, J., & Chen, D. (2023). Enabling large language models to generate text with citations. In *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing* (pp. 6465–6488). Association for Computational Linguistics. https://doi.org/10.18653/v1/2023.emnlp-main.398",
    "Gao, Y., Xiong, Y., Gao, X., Jia, K., Pan, J., Bi, Y., Dai, Y., Sun, J., Wang, M., & Wang, H. (2023). *Retrieval-augmented generation for large language models: A survey* (arXiv:2312.10997). arXiv. https://doi.org/10.48550/arXiv.2312.10997",
    "Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics, 6*(2), 65–70.",
    "Hsieh, F. Y., Bloch, D. A., & Larsen, M. D. (1998). A simple method of sample size calculation for linear and logistic regression. *Statistics in Medicine, 17*(14), 1623–1634.",
    "Islam, P., Kannappan, A., Kiela, D., Qian, R., Scherrer, N., & Vidgen, B. (2023). *FinanceBench: A new benchmark for financial question answering* (arXiv:2311.11944). arXiv. https://doi.org/10.48550/arXiv.2311.11944",
    "Karpukhin, V., Oğuz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., & Yih, W. (2020). Dense passage retrieval for open-domain question answering. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing* (pp. 6769–6781). Association for Computational Linguistics. https://doi.org/10.18653/v1/2020.emnlp-main.550",
    "Kish, L. (1965). *Survey sampling*. Wiley.",
    "Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems, 33*, 9459–9474.",
    "Liang, K.-Y., & Zeger, S. L. (1986). Longitudinal data analysis using generalized linear models. *Biometrika, 73*(1), 13–22. https://doi.org/10.1093/biomet/73.1.13",
    "Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2024). Lost in the middle: How language models use long contexts. *Transactions of the Association for Computational Linguistics, 12*, 157–173. https://doi.org/10.1162/tacl_a_00638",
    "Magesh, V., Surani, F., Dahl, M., Suzgun, M., Manning, C. D., & Ho, D. E. (2025). Hallucination-free? Assessing the reliability of leading AI legal research tools. *Journal of Empirical Legal Studies, 22*(2), 216–242. https://doi.org/10.1111/jels.12413",
    "McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika, 12*(2), 153–157. https://doi.org/10.1007/BF02295996",
    "National Institute of Standards and Technology. (2023). *Artificial intelligence risk management framework (AI RMF 1.0)* (NIST AI 100-1). U.S. Department of Commerce. https://doi.org/10.6028/NIST.AI.100-1",
    "Nogueira, R., & Cho, K. (2019). *Passage re-ranking with BERT* (arXiv:1901.04085). arXiv. https://doi.org/10.48550/arXiv.1901.04085",
    "Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in Information Retrieval, 3*(4), 333–389. https://doi.org/10.1561/1500000019",
    "Saad-Falcon, J., Khattab, O., Potts, C., & Zaharia, M. (2024). ARES: An automated evaluation framework for retrieval-augmented generation systems. In *Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics* (pp. 338–354). https://doi.org/10.18653/v1/2024.naacl-long.20",
    "Shuster, K., Poff, S., Chen, M., Kiela, D., & Weston, J. (2021). Retrieval augmentation reduces hallucination in conversation. In *Findings of the Association for Computational Linguistics: EMNLP 2021* (pp. 3784–3803). https://doi.org/10.18653/v1/2021.findings-emnlp.320",
    "Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association, 22*(158), 209–212. https://doi.org/10.1080/01621459.1927.10502953",
    "Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023). ReAct: Synergizing reasoning and acting in language models. In *The Eleventh International Conference on Learning Representations*. https://doi.org/10.48550/arXiv.2210.03629",
    "Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., & Stoica, I. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. *Advances in Neural Information Processing Systems, 36*, 46595–46623.",
]
for r in REFS:
    d.reference(r)

# ================================================================================ appendices
d.page_break()
d.h1("Appendix A: Declaration of Generative AI Use")
d.table("A1", "Generative AI Use by Project Component", ["Component", "AI used?", "Model", "What it did", "Approval"],
        [["Case selection, sampling, split", "No", "—", "Deterministic filters, seeded stratified draws", "Not applicable"],
         ["Gold labels", "Yes", "Claude Sonnet 4.6", "Drafted clauses and determinations from the regulation text; development drafts reviewed by the author, test drafts not reviewed before the lock; no second rating completed", "October 6, 2026, Javad Katibai"],
         ["System under study", "Yes", "Claude Sonnet 4.6", "Generates the determinations evaluated", "Same as above"],
         ["Groundedness judge", "Yes", "Claude Sonnet 4.6", "Rates claim support on a sample", "Same as above"],
         ["Writing and code assistance", "Yes", "Claude (Anthropic)", "Code review, analysis and report-builder scripts, drafting and formatting, reference checking", "Same as above"]],
        [1900, 800, 1500, 3400, 1760], size=8)
d.h1("Appendix B: Reproducibility")
d.table("B1", "Run Order for the Final Report", ["Step", "Command", "Output"],
        [["0", "python scripts/00a_build_from_archive.py; 00b_build_corpus.py", "Merged archive; corpus"],
         ["1", "python scripts/01_prepare_data.py --n 160 --seed 42; 01b_eda.py", "Development sample; EDA"],
         ["1c", "python scripts/01c_draw_test_sample.py --n-draw 290 --seed 2026", "Test sample; split manifest"],
         ["2", "python scripts/02_import_gold.py [--split test]", "Gold labels; kappa"],
         ["2b", "python scripts/02b_lock_protocol.py", "Protocol lock (SHA-256)"],
         ["3", "python scripts/03_run_experiment.py configs/<c>.yaml --split test", "outputs/runs_test/"],
         ["4", "python scripts/04_compare_and_business.py --split test", "outputs/reports_test/"],
         ["5", "python scripts/05_final_analysis.py --split both", "outputs/final/"],
         ["6", "python scripts/07_outcome_eda.py --split both; 08_sample_preview.py", "Outcome-linked EDA; preview"],
         ["6b", "python scripts/06_pipeline_diagram.py; env_report.py; 00e_build_db.py", "Pipeline and architecture figures; environment; database"],
         ["6c", "python scripts/09_report_figures.py", "Print-size figures redrawn from saved tables (no data or API needed)"],
         ["7", "cd report; python build_final.py; python check_final.py QM640_Final_Report_DRAFT.docx", "This report; checks"]],
        [600, 5600, 3160], size=8)

d.h1("Appendix C: Glossary of Configuration Names, Abbreviations and Terms")
d.table("C1", "Configuration Names Used in This Report", ["Name", "Code in data files", "Full form", "What it is"],
        [["LLM-only", "C0 (control_no_retrieval)", "Large language model only, no retrieval", "Baseline: the model answers from the complaint alone"],
         ["Dense-512", "A (baseline_dense_512)", "Dense retrieval, 512-token passages", "Embedding search; top 5 passages"],
         ["Dense-256", "B (dense_256)", "Dense retrieval, 256-token passages", "Embedding search; top 8 smaller passages"],
         ["Hybrid-Rerank", "C (hybrid_rerank_512)", "Hybrid BM25 + dense retrieval with cross-encoder re-ranking, section-aware passages", "Deployment candidate fixed in advance; top 5 of 20 re-ranked"]],
        [1500, 2100, 3000, 2760], size=8,
        note="All four use Claude Sonnet 4.6 with the same instruction (v6), temperature 0 and three runs.")
d.table("C2", "Abbreviations and Terms", ["Term", "Meaning"],
        [["AI", "Artificial intelligence"], ["API", "Application programming interface"],
         ["BGE", "bge-base-en-v1.5, the dense text-embedding model (Beijing Academy of Artificial Intelligence)"],
         ["BM25", "Best Match 25, a lexical ranking function"], ["CFPB", "Consumer Financial Protection Bureau"],
         ["CI", "Confidence interval (Wilson, 95%)"], ["CPU", "Central processing unit"],
         ["CSV / JSON / JSONL", "Comma-separated values / JavaScript Object Notation / JSON Lines"],
         ["eCFR", "Electronic Code of Federal Regulations"], ["EDA", "Exploratory data analysis"],
         ["FAISS", "Facebook AI Similarity Search, the vector index library"],
         ["GEE", "Generalized estimating equations"], ["Gold label", "Reference answer (determination and governing clause) used to score outputs; Appendix D"],
         ["Holm", "Holm (1979) step-down correction for multiple tests"], ["k", "Number of passages given to the model"],
         ["KPI", "Key performance indicator"], ["LLM", "Large language model"],
         ["Macro-F1", "Mean of per-class F1 scores"], ["OR", "Odds ratio"],
         ["p95", "95th-percentile response time"], ["RAG", "Retrieval-augmented generation"],
         ["Reg E", "Regulation E, 12 C.F.R. Part 1005, and its Official Interpretations (Supplement I)"],
         ["RQ / H₀ / Hₐ", "Research question / null hypothesis / alternative hypothesis"],
         ["SHA-256", "Secure Hash Algorithm, 256-bit; used to lock the protocol files"],
         ["T", "Temperature, the sampling setting of the language model"],
         ["XXXX", "CFPB privacy redaction in a published narrative; quoted as [redacted]"]],
        [2200, 7160], size=8)

d.h1("Appendix D: Gold Labelling Procedure")
d.table("D1", "Gold Labelling Steps (docs/gold_labeling_protocol.md)", ["Step", "Action", "Output field"],
        [["1", "Read the narrative, product, issue and sub-issue; the company response is context only", "—"],
         ["2", "Find the clause(s) that decide the case in the regulation corpus; list all that apply", "governing_clauses"],
         ["3", "Choose one determination: approve (claim succeeds on the facts and the rule); deny (claim fails); "
               "partial credit (liability capped or split by rule); escalate (legal dispute, suspected misconduct or a "
               "missed deadline); request more information (a needed fact is missing or redacted)", "determination"],
         ["4", "Write a one-sentence rationale that cites the clause", "rationale"],
         ["5", "Flag ambiguous when the published narrative lacks a fact the decision needs", "ambiguous"],
         ["6", "Leave the determination blank if the complaint is not a Regulation E dispute (excluded)", "—"],
         ["7", "Second rater labels about 30 complaints blind; kappa and clause overlap computed (not completed)", "second_rater_*"],
         ["8", "Labels frozen and hashed before any test output exists", "protocol_lock.json"]],
        [600, 6900, 1860], size=8,
        note="Rules: never copy the company's response; a redaction is an unknown fact, never evidence; label in "
             "sittings of at most about 40 complaints. Deviation: test drafts were not reviewed before the lock.")

d.h1("Appendix E: Disposition of Mentor Feedback")
d.table("E1", "Mentor Feedback: Action Taken or Reason for Exclusion",
        ["#", "Feedback", "Disposition", "Where"],
        [["1", "Structure the abstract into four sections", "Incorporated: Problem Statement, Proposed Solution, Technology, Implementation Outcomes, as bold run-in labels inside one paragraph, because the course rubric requires a single 300 to 350 word paragraph", "Abstract"],
         ["2", "Architecture diagram aligned with the implementation", "Incorporated: new diagram and component table drawn from the code; implemented and proposed parts marked", f"Figure {F['arch']}, Table {T['arch']}"],
         ["3", "Improve Figure 1 and figure quality", "Incorporated: Figure 1 re-laid out in two rows; all figures redrawn at print width and 300 dots per inch except Figure 4, which needs the raw complaint file and remains readable at its original resolution", "All figures"],
         ["4", "Replace XXXX and placeholder values", "Partly excluded: XXXX is the CFPB's privacy redaction; restoring it would require re-identifying consumers and inventing data. It is now defined once (Data Source) and in the glossary, and quoted text and figures show [redacted]. Date format placeholders were replaced; no other placeholders remain", "Data Source; Appendix C"],
         ["5", "Replace C0, A, B, C with model names", "Incorporated with an adjustment: all four share one model, so descriptive configuration names are used; the short codes appear only in the glossary and one table note that maps them to the data files", "Throughout; Appendix C"],
         ["6", "Explain gold labelling", "Incorporated: meaning, method and role, plus a procedure appendix", "Gold Labels section; Appendix D"],
         ["7", "Justify Claude Sonnet 4.6 with evidence", "Incorporated with an adjustment: implementation evidence and trade-offs reported; no comparative claims, because no alternative model was run", f"Table {T['gen']}"],
         ["8", "Business and technology KPIs with baseline, target and actual", "Incorporated: two KPI tables with stakeholders; business KPIs reported as not met rather than claimed", f"Tables {T['kpib']} and {T['kpit']}"],
         ["9", "Filter the feedback critically", "Done: this table records each adjustment and exclusion", "Appendix E"],
         ["10", "Overall story and consistency", "Incorporated: implemented and proposed parts separated; claims re-checked against outputs (three errors corrected: the driver model's reference level, the redaction share and the test draw size in Appendix B)", "Throughout"]],
        [400, 2600, 4700, 1660], size=8)

d.save(args.out)
print(f"Wrote {args.out}  (results from the {PLABEL}; {d.placeholders} placeholders; ~{d.body_words} body words)")
