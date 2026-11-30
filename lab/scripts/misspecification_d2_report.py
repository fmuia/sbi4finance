"""Figures and results.json for the revised discrepancy prior (D2) of the misspecification study.

D2 changes two things in the D1 model of misspecification_discrepancy.py. The prior floor of the amplitude a falls
from 10 to 1 basis point, so that data without a discrepancy are representable, and the network infers
logit(omega), so that its draws respect [0, 1]. This report compares the full-scale D1 and D2 networks with the
PyMC references of their own models, on SPX and on the synthetic market-like control, and with the exact i.i.d.
posterior (the notebook's narrow-prior reference) on the control, where no discrepancy exists.

Run from lab/ with PYTHONPATH=. :
    pixi run --locked -e core-reference python scripts/misspecification_d2_report.py
"""
import json
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from scripts import misspecification_study as base  # noqa: E402
from scripts import misspecification_discrepancy as disc  # noqa: E402

ROOT = LAB / "evidence" / "pilot-results"
ABLATION = ROOT / "2026-11-29" / "misspecification-ablation"
D1_EVIDENCE = ROOT / "2026-11-29" / "misspecification-discrepancy"
D1_RUN = ROOT / "2026-11-29" / "misspecification-full-scale" / "runs" / "D1-discrepancy-full"
D2 = ROOT / "2026-11-30" / "misspecification-d2"
D2_RUN = D2 / "runs" / "D2-discrepancy-full"
D1_LOCAL = D2 / "runs" / "D1-discrepancy-full"
CASES = ("market", "synthetic-market-like")
CASE_LABELS = {"market": "SPX quotes", "synthetic-market-like": "synthetic control (no discrepancy)"}


def load(path):
    return json.loads(Path(path).read_text())


def variant_draws(variant):
    disc.set_variant(variant)
    evidence = D1_EVIDENCE if variant == "D1" else D2
    run = D1_RUN if variant == "D1" else D2_RUN
    references = {case: disc.natural(disc.reference_draws(case, evidence)) for case in CASES}
    names = {case: disc.reference_name(case, evidence).name for case in CASES}
    with np.load(run / "draws-best.npz") as stored:
        network = {case: disc.natural(stored[case]) for case in CASES}
    return references, network, names


def interval(draws, level=.9):
    lo, mid, hi = np.quantile(draws, [(1 - level) / 2, .5, (1 + level) / 2], axis=0)
    return lo, mid, hi


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        from sbi4f_tutorial.shared import plots
        plots.style()
    except Exception:
        pass
    figures = D2 / "d2-figures"
    figures.mkdir(exist_ok=True)
    refs1, net1, names1 = variant_draws("D1")
    refs2, net2, names2 = variant_draws("D2")
    iid = {case: base.reference_draws(case, "narrow", ABLATION) for case in CASES}
    eval1, eval2 = load(D1_RUN / "evaluation-best.json"), load(D2_RUN / "evaluation-best.json")
    results = {"format": "misspecification_d2_results_v1", "references": {"D1": names1, "D2": names2}, "cases": {}}

    # Figure 1: 90% intervals of every parameter, on SPX and on the control.
    methods = [("PyMC, i.i.d. noise", iid, "#8c8c8c", 2.6), ("PyMC, D1", refs1, "#b35806", 2.6),
               ("network, D1", net1, "#f1a340", 1.4), ("PyMC, D2", refs2, "#1f4e79", 2.6),
               ("network, D2", net2, "#6baed6", 1.4)]
    fig, axes = plt.subplots(2, 9, figsize=(22, 6.4))
    for row, case in enumerate(CASES):
        for k in range(9):
            ax = axes[row, k]
            for j, (label, source, color, lw) in enumerate(methods):
                draws = source[case]
                if k >= draws.shape[1]:
                    continue
                lo, mid, hi = interval(draws[:, k])
                y = len(methods) - 1 - j
                ax.plot([lo, hi], [y, y], color=color, lw=lw, solid_capstyle="butt", label=label)
                ax.plot([mid], [y], "o", color=color, ms=4)
            if k == 6:
                from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
                ax.set_xscale("log")
                ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.xaxis.set_minor_formatter(NullFormatter())
            if k == 8:
                ax.axvline(1, color="black", lw=.6, ls=":")
            ax.set_yticks([])
            ax.set_ylim(-.7, len(methods) - .3)
            ax.set_title(disc.NATURAL_LABELS[k], fontsize=11)
            ax.tick_params(axis="x", labelsize=8)
        axes[row, 0].set_ylabel(CASE_LABELS[case], fontsize=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.suptitle("Medians and 90% intervals. Grey: the notebook's exact posterior under i.i.d. noise with c in [0.5, 2], "
                 "which has no discrepancy parameters.", y=.99)
    fig.tight_layout(rect=(0, .06, 1, .97))
    fig.savefig(figures / "d2-intervals.png", dpi=120)
    plt.close(fig)

    # Numbers: agreement with each model's own PyMC reference, and widths on the control against the exact
    # i.i.d. posterior, which is the right answer for data without a discrepancy.
    for case in CASES:
        entry = {}
        for variant, evaluation, refs, net in (("D1", eval1, refs1, net1), ("D2", eval2, refs2, net2)):
            cases = evaluation["cases"][case]
            omega = net[case][:, 8]
            entry[variant] = {
                "standardized_mean_error": cases.get("standardized_mean_error"),
                "width_ratio_to_own_reference": cases.get("width_ratio"),
                "outside_prior_fraction": cases.get("outside_prior_fraction"),
                "omega_outside_unit_interval": float(np.mean((omega < 0) | (omega > 1))),
                "reference_q05_50_95_natural": np.quantile(refs[case], [.05, .5, .95], axis=0),
                "network_q05_50_95_natural": np.quantile(net[case], [.05, .5, .95], axis=0),
                "heston_width_over_iid_reference": {
                    "reference": (np.diff(np.quantile(refs[case][:, :5], [.05, .95], axis=0), axis=0)[0]
                                  / np.diff(np.quantile(iid[case][:, :5], [.05, .95], axis=0), axis=0)[0]),
                    "network": (np.diff(np.quantile(net[case][:, :5], [.05, .95], axis=0), axis=0)[0]
                                / np.diff(np.quantile(iid[case][:, :5], [.05, .95], axis=0), axis=0)[0])}}
        results["cases"][case] = entry

    # Figure 2: calibration on simulated data. Holdouts from each model's own prior, and the local test on data
    # simulated at PyMC posterior draws for SPX.
    local = {}
    for variant, path in (("D1", D1_LOCAL / "local-best.json"), ("D2", D2_RUN / "local-best.json")):
        if path.exists():
            local[variant] = load(path)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    x = np.arange(9)
    for j, (variant, evaluation, color) in enumerate((("D1", eval1, "#f1a340"), ("D2", eval2, "#1f4e79"))):
        axes[0].bar(x + (j - .5) * .38, evaluation["holdout"]["max_coverage_error"], .38, color=color, label=variant)
        if variant in local:
            axes[1].bar(x + (j - .5) * .38, local[variant]["coverage"]["90"], .38, color=color, label=variant)
    axes[0].set(ylabel="largest coverage error", title="Calibration on 300 holdouts from each model's prior")
    axes[1].axhline(.9, color="black", lw=.8)
    axes[1].set(ylabel="share of data sets covered", ylim=(0, 1.02),
                title="Local test: 90% coverage on 100 data sets simulated near the SPX posterior")
    for ax in axes:
        ax.set_xticks(x, disc.NATURAL_LABELS, fontsize=9)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "d2-calibration.png", dpi=130)
    plt.close(fig)
    results["holdout_max_coverage_error"] = {"D1": eval1["holdout"]["max_coverage_error"],
                                             "D2": eval2["holdout"]["max_coverage_error"]}
    results["local_test"] = {v: {"coverage": r["coverage"], "median_error_over_reference_sd": r["median_error_over_reference_sd"],
                                 "reference": r["reference"]} for v, r in local.items()}
    for name in ("D2-market", "D2-synthetic-market-like"):
        path = D2 / "references" / name
        if (path / "diagnostics.json").exists():
            diagnostics = load(path / "diagnostics.json")
            run = load(path / "run.json")
            results.setdefault("reference_runs", {})[name] = {"seconds": run.get("seconds"),
                                                              "mcmc_diagnostics_passed": run.get("mcmc_diagnostics_passed"),
                                                              "diagnostics": diagnostics}
    base.write_json(D2 / "results.json", results)
    for case in CASES:
        for variant in ("D1", "D2"):
            e = results["cases"][case][variant]
            print(case, variant, "SME", np.round(e["standardized_mean_error"], 2).tolist(),
                  "width/own", np.round(e["width_ratio_to_own_reference"], 2).tolist(),
                  "omega outside", round(e["omega_outside_unit_interval"], 3),
                  "Heston width/iid ref", np.round(e["heston_width_over_iid_reference"]["reference"], 2).tolist(),
                  "net", np.round(e["heston_width_over_iid_reference"]["network"], 2).tolist())


if __name__ == "__main__":
    main()
