"""Turn raw run files into the paper's numbers: summary JSON + LaTeX tables + LaTeX macros.

Inputs : research/evaluation_results/runs/*.jsonl, acmr_tuned.json, imaging_eval.json
Outputs: research/evaluation_results/summary.json, paper/generated/*.tex
Nothing in paper/generated is edited by hand.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.research.analysis import paired_comparison, summarize_system  # noqa: E402
from src.research.replay import ABLATION_FLAGS, ablated, replay_acmr  # noqa: E402
from src.research.runner import load_records  # noqa: E402
from src.research.stats import holm  # noqa: E402
from src.research.systems import ACMRConfig  # noqa: E402

BASELINE_ORDER = [
    ("B0_LLM_ONLY", "B0 Closed-book LLM"),
    ("B1_VECTOR_RAG", "B1 Vector RAG"),
    ("B2_MEDICAL_RAG", "B2 Medical RAG (filtered)"),
    ("B3_HYBRID_GRAPH_RAG", "B3 Hybrid graph-vector RAG"),
    ("B4_CORRECTIVE_RAG", "B4 Corrective RAG"),
    ("B5_ADAPTIVE_RAG", "B5 Adaptive RAG"),
    ("B7_FIXED_MULTIAGENT", "B7 Fixed multi-agent"),
]
ACMR_ID = "PROPOSED_MEDAGENTX"
ABL_LABEL = {
    "no_srel": "w/o relevance gate $S_{rel}$", "no_graph": "w/o graph term $S_{graph}$",
    "no_contra": "w/o contradiction term $R_{contra}$", "no_verifier": "w/o verifier",
    "no_gate": "w/o abstention (hard gate)", "no_early_stop": "w/o early stopping",
}
BENCH_LABEL = {"medqa": "MedQA (USMLE)", "pubmedqa": "PubMedQA", "medmcqa": "MedMCQA"}


def f(x: float, d: int = 3) -> str:
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def pct(x: float, d: int = 1) -> str:
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{d}f}"


def acmr_records(probe: list[dict], cfg: ACMRConfig) -> list[dict]:
    out = []
    for r in probe:
        x = replay_acmr(r, cfg)
        out.append({"item_id": r["item_id"], "correct": x["correct"], "confidence": x["confidence"],
                    "abstained": x["abstained"], "prompt_tokens": x["total_tokens"], "completion_tokens": 0,
                    "latency_s": float("nan"), "rounds": x["rounds"]})
    return out


def summarize(recs, n_boot):
    s = summarize_system(recs, n_boot=n_boot)
    s["mean_latency_s"] = None if math.isnan(s["mean_latency_s"]) else s["mean_latency_s"]
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="research/evaluation_results/runs")
    ap.add_argument("--tuned", default="research/evaluation_results/acmr_tuned.json")
    ap.add_argument("--imaging", default="research/evaluation_results/imaging_eval.json")
    ap.add_argument("--out-json", default="research/evaluation_results/summary.json")
    ap.add_argument("--out-tex", default="paper/generated")
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    os.makedirs(args.out_tex, exist_ok=True)

    cfg = ACMRConfig(force_rounds=0)
    tuned = None
    if os.path.exists(args.tuned):
        tuned = json.load(open(args.tuned, encoding="utf-8"))
        cfg = ACMRConfig(high=tuned["chosen"]["high"], low=tuned["chosen"]["low"])

    summary = {"acmr_config": {"high": cfg.high, "low": cfg.low, "max_rounds": cfg.max_rounds, "k": cfg.k},
               "tuning": tuned and {k: tuned[k] for k in ("n_dev_items", "min_coverage", "chosen")},
               "benchmarks": {}}
    macros = [f"\\newcommand{{\\AcmrHigh}}{{{cfg.high:.2f}}}", f"\\newcommand{{\\AcmrLow}}{{{cfg.low:.2f}}}"]
    if tuned:
        macros.append(f"\\newcommand{{\\DevN}}{{{tuned['n_dev_items']}}}")
        macros.append(f"\\newcommand{{\\DevMinCov}}{{{pct(tuned['min_coverage'], 0)}}}")

    main_rows, abl_rows = [], []
    for bench in ["medqa", "pubmedqa", "medmcqa"]:
        files = {os.path.basename(p).split("__")[2].removesuffix(".jsonl"): p
                 for p in glob.glob(os.path.join(args.runs, f"{bench}__test__*.jsonl"))}
        if ACMR_ID not in files:
            continue
        probe = load_records(files[ACMR_ID])
        ids = {r["item_id"] for r in probe}
        # restrict every system to items every system completed (paired evaluation)
        recs = {sid: [r for r in load_records(p) if r["item_id"] in ids] for sid, p in files.items() if sid != ACMR_ID}
        common = set(ids)
        for v in recs.values():
            common &= {r["item_id"] for r in v}
        probe = [r for r in probe if r["item_id"] in common]
        recs = {k: [r for r in v if r["item_id"] in common] for k, v in recs.items()}
        acmr = acmr_records(probe, cfg)
        b = {"n": len(common), "systems": {}, "comparisons": {}, "ablations": {}}
        b["systems"][ACMR_ID] = summarize(acmr, args.n_boot)
        for sid, _ in BASELINE_ORDER:
            if sid in recs:
                b["systems"][sid] = summarize(recs[sid], args.n_boot)
        raw_p, keys = [], []
        for sid, _ in BASELINE_ORDER:
            if sid in recs:
                c = paired_comparison(acmr, recs[sid], n_boot=args.n_boot)
                b["comparisons"][sid] = c
                raw_p.append(c["p_value"])
                keys.append(sid)
        for sid, p_adj in zip(keys, holm(raw_p)):
            b["comparisons"][sid]["p_holm"] = p_adj
        for name in ABLATION_FLAGS:
            b["ablations"][name] = summarize(acmr_records(probe, ablated(cfg, name)), args.n_boot)
        summary["benchmarks"][bench] = b

        tag = {"medqa": "Medqa", "pubmedqa": "Pubmedqa", "medmcqa": "Medmcqa"}[bench]
        a = b["systems"][ACMR_ID]
        macros += [
            f"\\newcommand{{\\{tag}N}}{{{b['n']}}}",
            f"\\newcommand{{\\{tag}AcmrAcc}}{{{pct(a['accuracy'])}}}",
            f"\\newcommand{{\\{tag}AcmrCov}}{{{pct(a['coverage'])}}}",
            f"\\newcommand{{\\{tag}AcmrSelAcc}}{{{pct(a['accuracy_answered'])}}}",
            f"\\newcommand{{\\{tag}AcmrEce}}{{{f(a['ece'])}}}",
            f"\\newcommand{{\\{tag}AcmrAuroc}}{{{f(a['auroc'])}}}",
            f"\\newcommand{{\\{tag}AcmrTok}}{{{a['mean_tokens']:.0f}}}",
            f"\\newcommand{{\\{tag}AcmrRounds}}{{{a['mean_rounds']:.2f}}}",
        ]
        for sid, short in [("B0_LLM_ONLY", "Bzero"), ("B1_VECTOR_RAG", "Bone"), ("B7_FIXED_MULTIAGENT", "Bseven")]:
            if sid in b["systems"]:
                s = b["systems"][sid]
                macros += [f"\\newcommand{{\\{tag}{short}Acc}}{{{pct(s['accuracy'])}}}",
                           f"\\newcommand{{\\{tag}{short}Ece}}{{{f(s['ece'])}}}",
                           f"\\newcommand{{\\{tag}{short}Auroc}}{{{f(s['auroc'])}}}",
                           f"\\newcommand{{\\{tag}{short}Tok}}{{{s['mean_tokens']:.0f}}}"]
                if sid in b["comparisons"]:
                    macros.append(f"\\newcommand{{\\{tag}{short}P}}{{{f(b['comparisons'][sid]['p_holm'], 3)}}}")

        main_rows.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{BENCH_LABEL[bench]}, $n={b['n']}$}}}}\\\\")
        for sid, label in BASELINE_ORDER + [(ACMR_ID, "\\textbf{MedAgentX (ACMR)}")]:
            if sid not in b["systems"]:
                continue
            s = b["systems"][sid]
            p = b["comparisons"].get(sid, {}).get("p_holm")
            lo, hi = s["accuracy_ci"]
            main_rows.append(
                f"{label} & {pct(s['accuracy'])} [{pct(lo)}, {pct(hi)}] & {pct(s['coverage'], 0)} & "
                f"{pct(s['accuracy_answered'])} & {f(s['ece'])} & {f(s['auroc'])} & {f(s['aurc'])} & "
                f"{s['mean_tokens']:.0f} & {'--' if p is None else f(p)} \\\\")
        main_rows.append("\\midrule")

        abl_rows.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{BENCH_LABEL[bench]}, $n={b['n']}$}}}}\\\\")
        rows = [("Full ACMR", a)] + [(ABL_LABEL[k], v) for k, v in b["ablations"].items()]
        for label, s in rows:
            abl_rows.append(f"{label} & {pct(s['coverage'], 0)} & {pct(s['accuracy_answered'])} & "
                            f"{f(s['ece'])} & {f(s['aurc'])} & {s['mean_tokens']:.0f} \\\\")
        abl_rows.append("\\midrule")

    if main_rows:
        main_rows[-1] = "\\bottomrule"
        abl_rows[-1] = "\\bottomrule"
        open(os.path.join(args.out_tex, "tab_main_rows.tex"), "w", encoding="utf-8").write("\n".join(main_rows) + "\n")
        open(os.path.join(args.out_tex, "tab_ablation_rows.tex"), "w", encoding="utf-8").write("\n".join(abl_rows) + "\n")

    if os.path.exists(args.imaging):
        im = json.load(open(args.imaging, encoding="utf-8"))
        summary["imaging"] = im
        rows = []
        for name, r in im["findings"].items():
            op, dfr = r["operating_point"], r["fail_closed_deferral"]
            rows.append(
                f"{name.replace('_', ' ')} & {r['n_pos']} / {r['n_test']} & {f(r['auroc'])} [{f(r['auroc_ci'][0])}, {f(r['auroc_ci'][1])}] & "
                f"{pct(op['sensitivity'])} [{pct(op['sens_ci'][0])}, {pct(op['sens_ci'][1])}] & "
                f"{pct(op['specificity'])} [{pct(op['spec_ci'][0])}, {pct(op['spec_ci'][1])}] & "
                f"{pct(dfr['coverage'])} & {pct(dfr['accuracy_decided'])} \\\\")
        open(os.path.join(args.out_tex, "tab_imaging_rows.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")
        # conference-paper variant: ruled table rows + standalone imaging macros
        open(os.path.join(args.out_tex, "imaging_rows.tex"), "w", encoding="utf-8").write(
            "\n".join(r + " \\hline" for r in rows) + "\n")
        img_macros = [f"\\newcommand{{\\ImgN}}{{{im['n_images']}}}", f"\\newcommand{{\\ImgTest}}{{{im['test']}}}",
                      f"\\newcommand{{\\ImgDev}}{{{im['dev']}}}", f"\\newcommand{{\\ImgQcRej}}{{{im['qc_rejected']}}}",
                      f"\\newcommand{{\\ImgBand}}{{{im['band']:.2f}}}"]
        open(os.path.join(args.out_tex, "imaging_numbers.tex"), "w", encoding="utf-8").write("\n".join(img_macros) + "\n")
        macros += [f"\\newcommand{{\\ImgN}}{{{im['n_images']}}}", f"\\newcommand{{\\ImgTest}}{{{im['test']}}}",
                   f"\\newcommand{{\\ImgDev}}{{{im['dev']}}}", f"\\newcommand{{\\ImgQcRej}}{{{im['qc_rejected']}}}",
                   f"\\newcommand{{\\ImgBand}}{{{im['band']:.2f}}}"]
        ptx = im["findings"].get("Pneumothorax")
        if ptx:
            macros += [f"\\newcommand{{\\PtxAuroc}}{{{f(ptx['auroc'])}}}",
                       f"\\newcommand{{\\PtxPos}}{{{ptx['n_pos']}}}"]

    open(os.path.join(args.out_tex, "numbers.tex"), "w", encoding="utf-8").write("\n".join(macros) + "\n")
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=float)
    print("benchmarks:", list(summary["benchmarks"]), "imaging:", "imaging" in summary)


if __name__ == "__main__":
    main()
