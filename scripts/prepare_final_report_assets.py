"""Prepare report tables and figures from retained experiment artifacts.

No training, model selection or backtest is performed. The continuous annual
random diagnostics are computed from the already saved Monte Carlo NAV paths.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from stock_ranking.features.contracts import FEATURE_NAMES

REPORT = ROOT / "reports/review_20261125"
LATEX = REPORT / "latex"
REPORT_STATUS = "review draft"
SOURCES = {}


def source(path):
    path = ROOT / path
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def csv(path):
    original = source(path)
    data = pd.read_csv(original)
    name = original.parent.name+"--"+original.name
    shutil.copy2(original, REPORT / "evidence" / name)
    return data


def tex(value):
    return str(value).replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


def table(name, columns, rows, *, align=None, highlight_rows=()):
    align = align or "Y"+"r"*(len(columns)-1)
    content = [r"\begingroup\small\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.16}",
               r"\rowcolors{2}{blue!3}{white}",
               r"\begin{tabularx}{\linewidth}{@{}"+align+r"@{}}", r"\toprule",
               r"\rowcolor{blue!12}",
               " & ".join(r"\textbf{"+tex(x)+"}" for x in columns)+r" \\", r"\midrule"]
    for index, row in enumerate(rows):
        if index in highlight_rows:
            content.append(r"\rowcolor{teal!12}")
        content.append(" & ".join(tex(x) for x in row)+r" \\")
    content += [r"\bottomrule", r"\end{tabularx}\endgroup", ""]
    (LATEX / "tables" / (name+".tex")).write_text("\n".join(content))


def pct(value):
    return f"{100*value:+.2f}%"


def magnitude(value):
    return f"{100*value:.2f}%"


def prepare():
    for directory in (REPORT / "evidence", LATEX / "assets", LATEX / "tables"):
        directory.mkdir(parents=True, exist_ok=True)
    final = json.loads(source("configs/final/us47_ndcg64_top5_rank.json").read_text())
    source(final["checkpoint"]["path"])
    if SOURCES[final["checkpoint"]["path"]] != final["checkpoint"]["sha256"]:
        raise ValueError("Final checkpoint hash differs from its authoritative config")
    shutil.copy2(ROOT / "configs/final/us47_ndcg64_top5_rank.json", REPORT / "evidence/final_model_config.json")
    shutil.copy2(source(final["backtest_config"]), REPORT / "evidence/final_backtest_config.json")
    catalog = pd.DataFrame([{"feature_id": key, "name": FEATURE_NAMES[key],
                             "branch": "Temporal" if key.startswith("T") else "Snapshot"}
                            for key in final["dataset"]["feature_ids"]])
    catalog.to_csv(REPORT / "evidence/final_feature_catalog.csv", index=False)
    # Feature catalog is a longtable rather than a float so it can span pages.
    lines = [r"\small", r"\begin{longtable}{@{}llp{9cm}@{}}",
             r"\caption{Ordered final input schema: 10 temporal and 37 snapshot features.}\label{tab:feature-catalog}\\",
             r"\toprule ID & Branch & Feature name \\", r"\midrule\endhead"]
    lines += [f"{tex(row.feature_id)} & {row.branch} & {tex(row['name'])} \\\\" for _, row in catalog.iterrows()]
    lines += [r"\bottomrule\end{longtable}", r"\normalsize"]
    (LATEX / "tables/feature_catalog.tex").write_text("\n".join(lines)+"\n")
    window = csv("artifacts/modal/us47-windows-20261124T075132Z-0aac40/window_sweep.csv")
    table("windows", ["Horizon", "L20", "L60", "L120"],
          [[int(h)]+[f"{window.loc[window.horizon.eq(h)&window.lookback.eq(l),'validation_ndcg'].iloc[0]:.5f}"
                     for l in (20, 60, 120)] for h in (5, 10, 20)])
    ablation = csv("artifacts/modal/us47-ablations-20261124T083103Z-435a0e/ablation_comparison.csv")
    order = [(branch, head) for branch in ("parallel", "gru", "transformer")
             for head in ("all", "return", "volatility", "ltr")]
    head_names = {"all": "Three heads", "return": "Return", "volatility": "Volatility", "ltr": "LTR"}
    rows = []
    for branch, head in order:
        row = ablation.loc[ablation.branch_mode.eq(branch)&ablation.head_mode.eq(head)].iloc[0]
        rows.append([branch+" / "+head_names[head], f"{row.validation_ndcg:.5f}", f"{row.ndcg_at_5:.5f}",
                     f"{row.mean_rank_ic:+.5f}", f"{row.ic_at_10:+.5f}", f"{int(row.parameters):,}"])
    table("encoder_heads", ["Encoder / tasks", "NDCG10", "NDCG5", "IC", "IC@10", "Params"], rows)
    fusion = csv("artifacts/modal/us47-improve-custom-20261124T140153Z-07fdeb/output_fusion/seed_means.csv")
    table("fusion", ["Composition, alpha=0.5", "NDCG10", "NDCG5", "IC@10", "IC"],
          [[row.architecture, f"{row.ndcg_at_10:.5f}", f"{row.ndcg_at_5:.5f}", f"{row.ic_at_10:+.5f}", f"{row.rank_ic:+.5f}"]
           for row in fusion.loc[fusion.alpha.eq(.5)].itertuples()])
    adapt = csv("artifacts/analysis/us47-training-adaptations-20261125/comparison.csv")
    sub = adapt.loc[adapt.policy.eq("rank_top5") & adapt.selection.eq("q_ndcg10")
                    & adapt.candidate.isin(["control", "ema", "swa", "tail2"])]
    means = sub.groupby(["candidate", "year"], as_index=False)[["total_return", "q_ndcg10"]].mean()
    rows = []
    for name in ("control", "ema", "swa", "tail2"):
        a, b = [means.loc[means.candidate.eq(name)&means.year.eq(y)].iloc[0] for y in (2022, 2023)]
        rows.append([name, pct(a.total_return), pct(b.total_return), f"{a.q_ndcg10:.5f}", f"{b.q_ndcg10:.5f}"])
    table("training_adaptations", ["Method", "Return22", "Return23", "NDCG10/22", "NDCG10/23"], rows)
    soft = csv("artifacts/analysis/us47-soft-spearman-20261125/historical_protocol_means.csv")
    table("soft_spearman", ["Loss / epoch selection", "Return NDCG5", "Return IC", "q NDCG10"],
          [[row.candidate, f"{row.return_ndcg5:.5f}", f"{row.return_rank_ic:+.5f}", f"{row.q_ndcg10:.5f}"]
           for row in soft.sort_values(["spearman_weight", "selection_rule"]).itertuples()])
    feature = csv("artifacts/analysis/us47-ohlcv-rank-inputs-20261125/historical_protocol_means.csv")
    feature_history = csv("artifacts/analysis/us47-ohlcv-rank-inputs-20261125/historical_comparison.csv")
    feature_ci = csv("artifacts/analysis/us47-ohlcv-rank-inputs-20261125/historical_ndcg10_delta_ci.csv")
    fmeans = feature_history.groupby(["candidate", "year"]).total_return.mean()
    table("feature_ablation", ["Input", "Count", "q NDCG10", "q IC", "Return22", "Return23"],
          [[row.candidate, int(row.feature_count), f"{row.q_ndcg10:.5f}", f"{row.q_rank_ic:+.5f}",
            pct(fmeans[row.candidate, 2022]), pct(fmeans[row.candidate, 2023])] for row in feature.itertuples()])
    base = csv("artifacts/backtests/us47-original-ndcg64-multiyear-20261125/comparison.csv")
    random_root = "artifacts/backtests/us47-final-random-baseline-20261125"
    random = csv(random_root+"/comparison.csv")
    benchmarks = csv(random_root+"/benchmarks.csv")
    primary = "continuous_2024_2026_aug"
    real = benchmarks.loc[benchmarks.period.eq(primary)&benchmarks.offset.eq(0)].set_index("strategy")
    equal5 = base.loc[base.period.eq(primary)&base.strategy.eq("original_equal_top5")].iloc[0]
    labels = {"model": "Model / rank Top5", "equal_universe20": "Equal20 / rebalance20", "buy_hold_universe20": "Equal20 / buy-and-hold"}
    rows = [[labels[key], pct(real.loc[key].total_return), f"{real.loc[key].annualized_sharpe:.3f}", magnitude(real.loc[key].max_drawdown)]
            for key in ("model", "equal_universe20", "buy_hold_universe20")]
    rows.insert(1, ["Model / equal Top5", pct(equal5.total_return), f"{equal5.annualized_sharpe:.3f}", magnitude(equal5.max_drawdown)])
    r = random.loc[random.period.eq(primary)&random.offset.eq(0)].set_index("metric")
    rows += [["Random / marginal mean", pct(r.loc['total_return'].random_mean), f"{r.loc['annualized_sharpe'].random_mean:.3f}", magnitude(r.loc['max_drawdown'].random_mean)],
             ["Random / marginal median", pct(r.loc['total_return'].random_median), f"{r.loc['annualized_sharpe'].random_median:.3f}", magnitude(r.loc['max_drawdown'].random_median)]]
    table("primary_backtest", ["Strategy", "Net return", "Sharpe", "Max DD"], rows)
    costs = []
    for name in ("model", "equal_universe20", "buy_hold_universe20"):
        payload = json.loads(source(random_root+f"/{primary}_offset0/{name}/metrics.json").read_text())
        n, g = payload["net"], payload["gross"]
        costs.append([labels[name], pct(g["total_return"]), pct(n["total_return"]), f"{n['total_cost']:,.2f}", f"{n['total_two_sided_turnover']:.2f}"])
    table("costs", ["Strategy", "Gross", "Net", "Costs", "Turnover"], costs)
    table("random_tails", ["Metric", "Model", "Random median", "Model beats", "Random >= quality"],
          [[name, (pct(row.model) if name == "total_return" else magnitude(row.model) if name == "max_drawdown" else f"{row.model:.3f}"),
            (pct(row.random_median) if name == "total_return" else magnitude(row.random_median) if name == "max_drawdown" else f"{row.random_median:.3f}"),
            f"{row.model_percentile_better:.2f}%", f"{100*row.random_as_good_or_better_fraction:.2f}%"] for name, row in r.iterrows()])
    phases = random.loc[random.period.eq(primary)&random.metric.eq("total_return")].sort_values("offset")
    table("phase_sensitivity", ["Offset", "Model return", "Random median", "Model beats", "Random >= model"],
          [[int(row.offset), pct(row.model), pct(row.random_median), f"{row.model_percentile_better:.2f}%", f"{100*row.random_as_good_or_better_fraction:.2f}%"] for row in phases.itertuples()])
    annual_rows = []
    for year in (2023, 2024, 2025, 2026):
        p = str(year)
        a = benchmarks.loc[benchmarks.period.eq(p)&benchmarks.strategy.eq("model")].iloc[0]
        b = benchmarks.loc[benchmarks.period.eq(p)&benchmarks.strategy.eq("equal_universe20")].iloc[0]
        c = random.loc[random.period.eq(p)&random.metric.eq("total_return")].iloc[0]
        annual_rows.append([str(year)+( " Jan-Aug" if year == 2026 else ""), pct(a.total_return), pct(b.total_return), pct(c.random_median), f"{c.model_percentile_better:.2f}%"])
    table("annual_reset", ["Year", "Model", "Equal20", "Random median", "Model beats random"], annual_rows)
    contribution = csv(random_root+f"/{primary}_offset0/model_continuous_annual_attribution.csv")
    saved = source(random_root+f"/{primary}_offset0/random_paths.npz")
    annual_random = []
    with np.load(saved, allow_pickle=False) as archive:
        nav, dates = archive["nav"], pd.DatetimeIndex(archive["dates"])
        for year in (2024, 2025, 2026):
            idx = np.flatnonzero(dates.year == year)
            capital = np.full(len(nav), 100000.) if idx[0] == 0 else nav[:, idx[0]-1]
            values = nav[:, idx[-1]]/capital-1
            observed = contribution.loc[contribution.year.eq(year)].iloc[0]
            annual_random.append({"year": year, "model_total_return": observed.total_return,
                                  "random_mean_return": values.mean(), "random_median_return": np.median(values),
                                  "model_beats_fraction": float(np.mean(values < observed.total_return))})
    pd.DataFrame(annual_random).to_csv(REPORT / "evidence/continuous_annual_random_comparison.csv", index=False)
    table("annual_continuous", ["Year", "Model contribution", "Random median", "Model beats random"],
          [[row["year"], pct(row["model_total_return"]), pct(row["random_median_return"]), f"{100*row['model_beats_fraction']:.2f}%"] for row in annual_random])
    source(random_root+"/manifest.json")
    source(random_root+"/stored_artifacts_replay_audit.json")
    source("artifacts/analysis/us47-ohlcv-rank-inputs-20261125/zip_replay_audit.json")
    source("artifacts/selected/us47-final-ndcg64-top5-rank-20261125/replay_audit.json")
    source("data/processed/features/feature_manifest.json")
    selection = json.loads(source("artifacts/selected/us47-best-trained-ndcg10-final-20261124/selection_manifest.json").read_text())
    table("final_ranking", ["Metric", "Final model", "Uniform random expectation"],
          [["q NDCG@10", f"{final['selection']['native_value']:.5f}", "0.60916"],
           ["q NDCG@5", f"{selection['ndcg_at_5']:.5f}", "0.54336"],
           ["Full q Spearman IC, reference labels", f"{selection['rank_ic']:+.5f}", "0"],
           ["q Spearman IC@10, reference labels", f"{selection['ic_at_10']:+.5f}", "0"]])
    draw(window, ablation, feature_ci, phases, random_root, base, real, equal5)
    from report_experiment_gallery import prepare_gallery
    source("scripts/report_experiment_gallery.py")
    prepare_gallery(ROOT, REPORT, LATEX, csv, table, source)
    (REPORT / "evidence_manifest.json").write_text(json.dumps({
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "report_status": REPORT_STATUS, "source_sha256": SOURCES,
        "primary_checkpoint_sha256": final["checkpoint"]["sha256"],
        "no_training_or_reselection": True, "test_and_reserve_previously_inspected": True,
        "note": "Tables are regenerated from retained CSV/JSON; continuous annual random summaries are derived from saved NAV, not new backtests."
    }, indent=2)+"\n")
    print("Prepared report assets:", LATEX)
    print(pd.DataFrame(annual_random).to_string(index=False))


def draw(window, ablation, feature_ci, phases, random_root, base, real, equal5):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stock-ranking-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    root = ROOT / random_root
    d = root / "continuous_2024_2026_aug_offset0"
    bands = pd.read_csv(source(d / "random_nav_bands.csv"), parse_dates=["date"])
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained", gridspec_kw={"height_ratios": [2, 1]})
    axes[0].fill_between(bands.date, bands.p5/100000, bands.p95/100000, color="#97bdd8", alpha=.25, label="Random pointwise 5-95%")
    axes[0].plot(bands.date, bands.p50/100000, color="#4c7899", label="Random pointwise median")
    paths = [(d/"model/daily.csv", "Final: rank Top-5", "#ad3935"),
             (ROOT / "artifacts/backtests/us47-original-ndcg64-multiyear-20261125/continuous_2024_2026_aug/original_equal_top5/daily.csv", "Same model: equal Top-5", "#c48d29"),
             (d/"equal_universe20/daily.csv", "Equal-weight universe20", "#3d5450")]
    for path, label, color in paths:
        source(path)
        data = pd.read_csv(path, parse_dates=["date"])
        axes[0].plot(data.date, data.nav/100000, color=color, label=label, linewidth=1.4)
        axes[1].plot(data.date, 100*(data.nav/data.nav.cummax()-1), color=color, label=label, linewidth=1.1)
    axes[0].set(ylabel="Net NAV / initial capital", title="Frozen checkpoint; continuous portfolio, Jan2024-Aug2026")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[1].set(ylabel="Drawdown (%)")
    fig.savefig(LATEX / "assets/final_equity_drawdown.pdf")
    plt.close(fig)
    for original, name in (("random_metric_distributions.png", "random_distributions.png"),):
        shutil.copy2(source(root / original), LATEX / "assets" / name)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), layout="constrained")
    for ax, data, xlabel, ylabel, cmap in (
        (axes[0], window.pivot(index="horizon", columns="lookback", values="validation_ndcg"), "Lookback (sessions)", "Horizon", "Blues"),
        (axes[1], ablation.pivot(index="branch_mode", columns="head_mode", values="validation_ndcg").reindex(index=["parallel", "gru", "transformer"],columns=["all", "return", "volatility", "ltr"]), "Enabled task(s)", "Encoder", "Blues")):
        im = ax.imshow(data.to_numpy(), cmap=cmap, aspect="auto")
        for (i, j), value in np.ndenumerate(data.to_numpy()):
            ax.text(j, i, f"{value:.3f}", ha="center", va="center", color="white" if value > (data.to_numpy().min()+data.to_numpy().max())/2 else "black", fontsize=9)
        ax.set(xticks=np.arange(len(data.columns)), xticklabels=data.columns,
               yticks=np.arange(len(data.index)), yticklabels=data.index, xlabel=xlabel, ylabel=ylabel)
    axes[0].set_title("Window sweep: q NDCG@10")
    axes[1].set_title("Historical encoder/head ablation")
    fig.savefig(LATEX / "assets/window_encoder_ablation.pdf")
    plt.close(fig)
    ci = feature_ci.loc[feature_ci.candidate.ne("base47")].sort_values("candidate")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), layout="constrained")
    center = ci.mean_q_ndcg10_delta.to_numpy()
    axes[0].errorbar(center, np.arange(len(ci)), xerr=np.array([center-ci.ci95_low.to_numpy(), ci.ci95_high.to_numpy()-center]), fmt="o", capsize=4)
    axes[0].axvline(0, linestyle="--", color="gray")
    axes[0].set(yticks=np.arange(len(ci)), yticklabels=ci.candidate,
                xticks=[-.01, -.005, 0., .005], xticklabels=["-0.010", "-0.005", "0.000", "+0.005"],
                xlabel="Delta q NDCG@10 vs original47", title="Feature inputs: block bootstrap 95% CI")
    axes[1].fill_between(phases.offset, 100*phases.random_p05, 100*phases.random_p95, color="#97bdd8", alpha=.3, label="Random 5-95%")
    axes[1].plot(phases.offset, 100*phases.random_median, "o-", color="#4c7899", label="Random median")
    axes[1].plot(phases.offset, 100*phases.model, "o-", color="#ad3935", label="Frozen model")
    axes[1].set(xlabel="Signal-start offset (sessions)", ylabel="Total return (%)", xticks=[0, 5, 10, 15], title="Continuous calendar sensitivity")
    axes[1].legend(fontsize=8)
    fig.savefig(LATEX / "assets/features_and_phase.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=REPORT,
                        help="Report directory containing latex/ and evidence/.")
    parser.add_argument("--status", choices=("review draft", "final report"), default=REPORT_STATUS)
    args = parser.parse_args()
    REPORT = args.report_dir.resolve()
    LATEX = REPORT / "latex"
    REPORT_STATUS = args.status
    prepare()
