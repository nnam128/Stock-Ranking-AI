"""Curated quantitative panels for the report; retained results only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def prepare_gallery(root, report, latex, csv, table, source):
    def trained(run):
        data = csv(f"artifacts/modal/{run}/improvement_comparison.csv")
        return data.loc[data.stage.eq("trained")].copy()

    def read_json(path):
        return json.loads(source(path).read_text())

    screening_run = "us47-improve-20261124T090825Z-9578fc"
    screening = trained(screening_run)
    screening_ids = ["small_return_scratch", "large_return_scratch", "return_direct", "return_frozen", "return_warm5"]
    pretty = {"small_return_scratch": "64x1 scratch", "large_return_scratch": "128x2 scratch",
              "return_direct": "128x2 SSL + joint FT", "return_frozen": "128x2 SSL + frozen",
              "return_warm5": "128x2 SSL + warm5"}
    screen_rows, screen_selected = [], []
    for name in screening_ids:
        row = screening.loc[screening.trial.eq(name)].iloc[0]
        config = read_json(f"artifacts/modal/{screening_run}/{name}/experiment.json")
        training = config["training"]
        lr = "frozen" if training["freeze_encoders"] else f"{training['encoder_learning_rate']:.0e}"
        screen_rows.append([pretty[name], lr, f"{row.ndcg_at_5:.5f}", f"{row.ndcg_at_10:.5f}", int(row.epoch), f"{int(row.parameters):,}"])
        screen_selected.append({**row.to_dict(), "label": pretty[name], "encoder_lr": lr,
                                "dropout": config["model"]["dropout"],
                                "encoder_warmup_epochs": training["encoder_warmup_epochs"]})
    table("capacity_finetune", ["Return protocol", "Enc. LR", "q@5", "q@10", "Epoch", "Params"], screen_rows,
          highlight_rows=(2,))
    pd.DataFrame(screen_selected).to_csv(report / "evidence/curated_capacity_screen.csv", index=False)

    lr_root = "artifacts/modal/us47-finetune-20261124T084611Z-bd6cb9"
    lr = csv(lr_root+"/finetune_comparison.csv")
    read_json(lr_root+"/finetune_plan.json")
    table("finetune_lr_diagnostics", ["Tasks / LR", "Head LR", "Enc. LR", "IC before", "IC after", "Train IC", "FT epoch"],
          [[("3 heads" if row.head_mode == "all" else "Return")+(" / base" if row.trial.endswith("div1") else " /10"), f"{row.learning_rate:.0e}", f"{row.encoder_learning_rate:.0e}",
            f"{row.initial_rank_ic:+.4f}", f"{row.finetuned_rank_ic:+.4f}", f"{row.train_ic:+.4f}", int(row.best_finetuned_epoch)] for row in lr.itertuples()])

    replicate = trained("us47-improve-replicate-20261124T091757Z-bac7af")
    full_run = "us47-improve-custom-20261124T093421Z-9366ff"
    full = trained(full_run)
    seed_rows = []
    for cohort, data, seeds in (("596 / IC", replicate, (7, 42, 99)), ("655 / q@10", full, (7, 42))):
        for seed in seeds:
            a = data.loc[data.seed.eq(seed) & data.trial.str.contains("direct")].iloc[0]
            b = data.loc[data.seed.eq(seed) & data.trial.str.contains("frozen")].iloc[0]
            seed_rows.append([cohort, seed, f"{a.ndcg_at_10:.5f}", f"{b.ndcg_at_10:.5f}", f"{a.ndcg_at_10-b.ndcg_at_10:+.5f}"])
    table("seeds_freezing", ["Train / selection", "Seed", "Joint FT q@10", "Frozen q@10", "Delta"], seed_rows)

    histories, ssl_history, before_after = [], [], []
    for seed in (7, 42):
        folder = f"artifacts/modal/{full_run}/return_direct_full_seed{seed}"
        summary = read_json(folder+"/summary.json")
        initial = read_json(folder+"/initial_validation.json")["validation"]
        ssl = read_json(folder+"/pretraining_summary.json")
        lines = [json.loads(line) for line in source(folder+"/history.jsonl").read_text().splitlines()]
        for line in lines:
            histories.append({"seed": seed, "epoch": line["epoch"], "train_huber": line["training"]["total_loss"],
                              "q_ndcg10": line["validation"]["final_ndcg"], "q_ic": line["validation"]["rank_ic"],
                              "selected_epoch": summary["best_finetuned_epoch"]})
        histories.append({"seed": seed, "epoch": 0, "train_huber": np.nan,
                          "q_ndcg10": initial["final_ndcg"], "q_ic": initial["rank_ic"],
                          "selected_epoch": summary["best_finetuned_epoch"]})
        for line in map(json.loads, source(folder+"/pretraining_history.jsonl").read_text().splitlines()):
            ssl_history.append({"seed": seed, "epoch": line["epoch"], "ssl_train": line["training"]["loss"],
                                "ssl_validation": line["internal_validation"]["loss"], "selected_epoch": ssl["best_epoch"]})
        before_after.append({"seed": seed, "initial_ndcg10": initial["final_ndcg"], "best_finetuned_ndcg10": summary["best_finetuned_ndcg"],
                             "ndcg10_delta": summary["best_finetuned_ndcg"]-initial["final_ndcg"],
                             "best_finetuned_epoch": summary["best_finetuned_epoch"], "epochs_completed": summary["epochs_completed"],
                             "ssl_epoch": ssl["best_epoch"]})
    histories, ssl_history, before_after = map(pd.DataFrame, (histories, ssl_history, before_after))
    for name, data in (("final_finetune_epochs", histories), ("final_ssl_epochs", ssl_history), ("final_before_after", before_after)):
        data.to_csv(report / f"evidence/{name}.csv", index=False)
    table("final_before_after", ["Seed", "SSL epoch", "Initial q@10", "Trained q@10", "Delta", "FT epoch"],
          [[int(row.seed), int(row.ssl_epoch), f"{row.initial_ndcg10:.5f}", f"{row.best_finetuned_ndcg10:.5f}",
            f"{row.ndcg10_delta:+.5f}", int(row.best_finetuned_epoch)] for row in before_after.itertuples()], highlight_rows=(0,))
    later = csv("artifacts/analysis/us47-ohlcv-rank-inputs-20261125/later_comparison.csv")
    later = later.loc[later.role.eq("control") & later.period.eq("continuous_2024_2026_aug")].sort_values("seed")
    table("final_seed_portfolios", ["Seed", "q@10 / 2023", "Net return", "Sharpe", "Max DD"],
          [[int(row.seed), f"{before_after.loc[before_after.seed.eq(row.seed),'best_finetuned_ndcg10'].iloc[0]:.5f}",
            f"{100*row.total_return:+.2f}%", f"{row.annualized_sharpe:.3f}", f"{100*row.max_drawdown:.2f}%"] for row in later.itertuples()],
          highlight_rows=(0,))

    two_head_run = "us47-improve-custom-20261124T131653Z-592448"
    two_head = trained(two_head_run)
    two_head["vol_weight"] = two_head.trial.map(lambda name: .1 if "v010" in name else .25 if "v025" in name else 1.)
    for row in two_head.itertuples():
        config = read_json(f"artifacts/modal/{two_head_run}/{row.trial}/experiment.json")
        assert config["loss"]["log_volatility_weight"] == row.vol_weight
    weight_rows = []
    for weight in (.1, .25, 1.):
        a = two_head.loc[two_head.vol_weight.eq(weight)&two_head.seed.eq(7)].iloc[0]
        b = two_head.loc[two_head.vol_weight.eq(weight)&two_head.seed.eq(42)].iloc[0]
        weight_rows.append([weight, f"{a.ndcg_at_10:.5f}", f"{b.ndcg_at_10:.5f}", f"{(a.ndcg_at_10+b.ndcg_at_10)/2:.5f}", f"{(a.rank_ic+b.rank_ic)/2:+.5f}"])
    table("volatility_loss_weights", ["Vol loss weight", "q@10 seed7", "q@10 seed42", "Mean q@10", "Mean IC"], weight_rows)
    rank_loss = csv("artifacts/analysis/us47-top5-improvements-20261124/training_comparison.csv")
    ranking_rows = []
    for weight in (0., .1, .3):
        a = rank_loss.loc[rank_loss.return_ranking_weight.eq(weight)&rank_loss.seed.eq(7)].iloc[0]
        b = rank_loss.loc[rank_loss.return_ranking_weight.eq(weight)&rank_loss.seed.eq(42)].iloc[0]
        ranking_rows.append([weight, f"{a.selection_ndcg10:.5f}", f"{b.selection_ndcg10:.5f}", f"{100*a.total_return:+.2f}%", f"{100*b.total_return:+.2f}%"])
    table("return_ranking_weights", ["Rank loss weight", "q@10 seed7", "q@10 seed42", "Return seed7", "Return seed42"], ranking_rows,
          highlight_rows=(0,))
    adaptations = csv("artifacts/analysis/us47-training-adaptations-20261125/comparison.csv")
    adaptations = adaptations.loc[adaptations.policy.eq("rank_top5") & adaptations.selection.eq("q_ndcg10")
                                  & adaptations.candidate.isin(["control", "ema", "swa", "tail2"])]
    adapts_rows = []
    for method in ("control", "ema", "swa", "tail2"):
        for seed in (7, 42):
            a = adaptations.loc[adaptations.candidate.eq(method)&adaptations.seed.eq(seed)&adaptations.year.eq(2022)].iloc[0]
            b = adaptations.loc[adaptations.candidate.eq(method)&adaptations.seed.eq(seed)&adaptations.year.eq(2023)].iloc[0]
            adapts_rows.append([method, seed, f"{100*a.total_return:+.2f}%", f"{100*b.total_return:+.2f}%", f"{b.annualized_sharpe:.3f}", f"{100*b.max_drawdown:.2f}%"])
    table("adaptations_by_seed", ["Method", "Seed", "Return22", "Return23", "Sharpe23", "DD23"], adapts_rows)
    policies = []
    for seed, run in ((7, "us47-top5-improvements-20261124"), (42, "us47-top5-improvements-seed42-20261124")):
        d = csv(f"artifacts/analysis/{run}/comparison.csv")
        policies.append(d.assign(seed=seed))
    policies = pd.concat(policies, ignore_index=True)
    policy_rows = []
    for policy in ("baseline_top5", "buffer_top7", "inverse_volatility60", "minimum_variance60"):
        a, b = [policies.loc[policies.strategy.eq(policy)&policies.seed.eq(seed)].iloc[0] for seed in (7,42)]
        policy_rows.append([policy.replace("_", " "), f"{100*a.total_return:+.2f}%", f"{a.annualized_sharpe:.2f}", f"{100*a.max_drawdown:.2f}%",
                            f"{100*b.total_return:+.2f}%", f"{b.annualized_sharpe:.2f}", f"{100*b.max_drawdown:.2f}%"])
    table("portfolio_policy_search", ["Policy", "R7", "S7", "DD7", "R42", "S42", "DD42"], policy_rows)
    table("experiment_roadmap", ["Question", "Retained comparison", "What is controlled?"], [
        ["Window / horizon", "9 cells: L20/60/120 x H5/10/20", "596 train dates; seed42; three tasks"],
        ["Encoder / tasks", "3 branches x 4 head choices", "Same dates; IC-based epoch selection"],
        ["Fine-tuning / capacity", "Scratch, SSL, joint, frozen, warm5", "Return-only screening; note LR/dropout changes"],
        ["Learning rate", "4 shared-start LR/task diagnostics", "Same pretrained weights; pre/post comparison"],
        ["Random seeds", "7/42/99 at596; 7/42 at655", "Within each cohort, joint versus frozen"],
        ["Loss weights", "Vol0.1/0.25/1; rank0/0.1/0.3", "Two seeds; task/scoring conventions recorded"],
        ["Weight averaging", "Control / EMA / SWA / tail2", "Two folds x two seeds; same portfolio rule"],
        ["Feature inputs", "47/52/57/62 inputs;16 training runs", "Two folds x two seeds; initial outputs preserved"],
        ["Investment policy", "Equal/rank Top5; risk weights; random", "Same stocks, timeline, and cost conventions"]], align="YYY")
    draw_gallery(root, latex, source, pd.DataFrame(screen_selected), lr, replicate, full,
                 histories, ssl_history, before_after, later, two_head, rank_loss, adaptations, policies)


def draw_gallery(root, latex, source, screening, lr, replicate, full, history, ssl, before_after, later, two_head, rank_loss, adaptations, policies):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    colors = {7: "#227c9d", 42: "#d47b2d", 99: "#7362a3"}
    plt.rcParams.update({"font.size": 9, "axes.titleweight": "bold", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": False})
    benchmark_table = pd.read_csv(source("artifacts/analysis/us47-training-adaptations-20261125/universe_benchmarks.csv"))
    primary_table = pd.read_csv(source("artifacts/backtests/us47-original-ndcg64-multiyear-20261125/comparison.csv"))
    equal20_primary = primary_table.loc[primary_table.period.eq("continuous_2024_2026_aug")&primary_table.strategy.eq("equal_universe20"),'total_return'].iloc[0]
    def save(fig, name):
        fig.savefig(latex / f"assets/{name}.pdf")
        preview = root / "tmp/pdfs/report_gallery"
        preview.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview / f"{name}.png", dpi=140)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 5.7), layout="constrained")
    for seed in (7, 42):
        a = ssl.loc[ssl.seed.eq(seed)].sort_values("epoch")
        b = history.loc[history.seed.eq(seed)].sort_values("epoch")
        axes[0,0].plot(a.epoch, a.ssl_validation, color=colors[seed], label=f"seed{seed}")
        pick = a.loc[a.epoch.eq(a.selected_epoch.iloc[0])].iloc[0]
        axes[0,0].scatter(pick.epoch, pick.ssl_validation, color=colors[seed], edgecolor="black", s=35, zorder=4)
        axes[0,1].plot(b.epoch, b.train_huber, color=colors[seed], label=f"seed{seed}")
        for ax, metric in ((axes[1,0], "q_ndcg10"), (axes[1,1], "q_ic")):
            ax.plot(b.epoch, b[metric], color=colors[seed], marker=".", markersize=4)
            pick = b.loc[b.epoch.eq(b.selected_epoch.iloc[0])].iloc[0]
            ax.scatter(pick.epoch, pick[metric], color=colors[seed], edgecolor="black", s=40, zorder=4)
            ax.scatter(0, b.iloc[0][metric], color=colors[seed], marker="D", s=35, zorder=4)
    for ax in axes.flat:
        ax.set_xlabel("Epoch");ax.grid(axis="y", alpha=.16)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    axes[0,0].set(title="SSL internal validation", ylabel="Reconstruction loss")
    axes[0,1].set(title="Supervised training", ylabel="Mean Huber loss")
    axes[1,0].set(title="Validation q NDCG@10", ylabel="q NDCG@10")
    axes[1,0].axhline(.6091581250460669, color="gray", linestyle="--", linewidth=1, label="Random-order expectation")
    axes[1,1].set(title="Validation q Spearman IC", ylabel="Full-universe IC")
    axes[1,1].axhline(0, color="gray", linestyle="--", linewidth=1)
    axes[0,0].legend();axes[1,0].legend(loc="lower right", fontsize=7)
    save(fig, "learning_dynamics")

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4), layout="constrained")
    y=np.arange(len(screening)); values=screening.ndcg_at_5.to_numpy()
    axes[0].scatter(values, y, c=["#a8b6be", "#788f9e", "#227c9d", "#79b7a8", "#dbab6a"], s=70, zorder=3)
    for i,value in enumerate(values):axes[0].text(value+.001, i, f"{value:.4f}", va="center", fontsize=8)
    axes[0].set(yticks=y, yticklabels=screening.label, xlim=(.5,.615), xlabel="q NDCG@5 (screening criterion)", title="Capacity and adaptation: seed42")
    axes[0].invert_yaxis();axes[0].axvline(.5433592636, color="gray", linestyle="--", linewidth=1)
    for i,row in enumerate(lr.itertuples()):
        c="#227c9d" if row.head_mode=="return" else "#d47b2d"
        axes[1].plot([row.initial_rank_ic,row.finetuned_rank_ic],[i,i], color=c, linewidth=2)
        axes[1].scatter(row.initial_rank_ic,i,facecolors="white",edgecolors=c,s=42)
        axes[1].scatter(row.finetuned_rank_ic,i,color=c,s=42)
    axes[1].set(yticks=np.arange(len(lr)),yticklabels=[("3 heads" if row.head_mode=="all" else "Return")+(" / base" if row.trial.endswith("div1") else " / LR/10") for row in lr.itertuples()],
                xlabel="q Spearman IC", title="Shared-start learning rate\nOpen: initial; filled: trained")
    axes[1].axvline(0,color="gray",linestyle="--",linewidth=1);axes[1].invert_yaxis()
    axes[0].grid(axis="x",alpha=.16)
    save(fig,"capacity_and_lr")

    fig,axes=plt.subplots(1,3,figsize=(10.1,3.25),layout="constrained")
    for ax,data,seeds,title in ((axes[0],replicate,(7,42,99),"596 train dates; IC selection"),
                               (axes[1],full,(7,42),"655 train dates; q@10 selection")):
        for policy,color in (("direct","#227c9d"),("frozen","#d47b2d")):
            a=[data.loc[data.seed.eq(seed)&data.trial.str.contains(policy),'ndcg_at_10'].iloc[0] for seed in seeds]
            ax.plot(np.arange(len(seeds)),a,"o-",label="Joint FT" if policy=="direct" else "Frozen encoders",color=color)
        ax.set(xticks=np.arange(len(seeds)),xticklabels=seeds,xlabel="Seed",ylabel="Reference q NDCG@10",title=title)
        ax.legend(fontsize=7);ax.grid(axis="y",alpha=.16)
    axes[2].bar(np.arange(2),100*later.total_return,color=[colors[int(s)] for s in later.seed],width=.55)
    for i,row in enumerate(later.itertuples()):axes[2].text(i,100*row.total_return+3,f"{100*row.total_return:.2f}%",ha="center",fontsize=8)
    axes[2].axhline(100*equal20_primary,color="#536b5c",linestyle="--",label="Equal20")
    axes[2].set(xticks=[0,1],xticklabels=later.seed,xlabel="Seed",ylabel="Net total return (%)",title="2024-Aug2026; rank Top5",ylim=(0,245))
    axes[2].legend(fontsize=7)
    save(fig,"seed_and_freezing")

    fig,axes=plt.subplots(1,2,figsize=(9.4,3.25),layout="constrained")
    for seed in (7,42):
        a=two_head.loc[two_head.seed.eq(seed)].sort_values("vol_weight")
        axes[0].plot(np.arange(3),a.ndcg_at_10,"o-",color=colors[seed],label=f"seed{seed}")
        b=rank_loss.loc[rank_loss.seed.eq(seed)].sort_values("return_ranking_weight")
        axes[1].plot(np.arange(3),100*b.total_return,"o-",color=colors[seed],label=f"seed{seed}")
    axes[0].set(xticks=[0,1,2],xticklabels=[.1,.25,1.],xlabel="Volatility Huber weight (return weight=1)",ylabel="Reference q NDCG@10",title="Two-head return/risk ranking")
    axes[1].set(xticks=[0,1,2],xticklabels=[0,.1,.3],xlabel="Return-ranking auxiliary weight",ylabel="2023 net return (%)",title="Same return head; equal Top5")
    for ax in axes:ax.legend(fontsize=8);ax.grid(axis="y",alpha=.16)
    save(fig,"loss_weight_sweeps")

    fig,axes=plt.subplots(1,2,figsize=(9.4,3.4),layout="constrained")
    methods=["control","ema","swa","tail2"]
    for ax,year in ((axes[0],2022),(axes[1],2023)):
        benchmark=100*benchmark_table.loc[benchmark_table.year.eq(year),'total_return'].iloc[0]
        for offset,seed in ((-.18,7),(.18,42)):
            values=[100*adaptations.loc[adaptations.candidate.eq(m)&adaptations.seed.eq(seed)&adaptations.year.eq(year),'total_return'].iloc[0] for m in methods]
            bars=ax.bar(np.arange(4)+offset,values,.34,color=colors[seed],label=f"seed{seed}")
            for bar,value in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,value+1 if value>=0 else value-1.3,f"{value:.1f}",ha="center",va="bottom" if value>=0 else "top",fontsize=7)
        ax.axhline(benchmark,color="#536b5c",linestyle="--",linewidth=1,label="Equal20")
        ax.set(xticks=np.arange(4),xticklabels=["Control","EMA","SWA","Tail2"],ylabel="Net total return (%)",title=f"Validation {year}; rank Top5")
        ax.legend(fontsize=7,ncol=3,loc="upper right" if year==2022 else "upper left");ax.grid(axis="y",alpha=.16)
        ax.set_ylim((-60,6) if year==2022 else (0,180))
    save(fig,"averaging_regimes")

    fusion=pd.read_csv(source("artifacts/modal/us47-improve-custom-20261124T140153Z-07fdeb/output_fusion/seed_means.csv"))
    fig,axes=plt.subplots(1,2,figsize=(9.4,3.1),layout="constrained")
    for name,color in (("concat","#227c9d"),("output","#d47b2d")):
        a=fusion.loc[fusion.architecture.eq(name)].sort_values("alpha")
        for ax,metric in zip(axes,("ndcg_at_10","ic_at_10")):
            ax.plot(a.alpha,a[metric],"o-",color=color,label=name)
    for ax in axes:ax.axvline(.5,color="gray",linestyle="--",linewidth=1);ax.set_xlabel("Output rank-fusion alpha");ax.legend(fontsize=8);ax.grid(axis="y",alpha=.16)
    axes[0].set(ylabel="q NDCG@10",title="Primary comparison at alpha=0.5")
    axes[1].set(ylabel="q Spearman IC@10",title="Top10 metric can disagree with NDCG")
    save(fig,"fusion_alpha_sweep")

    original=pd.read_csv(source("artifacts/backtests/us47-original-ndcg64-multiyear-20261125/comparison.csv"))
    original=original.loc[original.period.eq("continuous_2024_2026_aug")].set_index("strategy")
    random=pd.read_csv(source("artifacts/backtests/us47-final-random-baseline-20261125/comparison.csv"))
    random=random.loc[random.period.eq("continuous_2024_2026_aug")&random.offset.eq(0)].set_index("metric")
    labels=["Model\nrank5","Same model\nequal5","Equal\nuniverse20","Random\nmedian"]
    fig,axes=plt.subplots(1,3,figsize=(10,3.1),layout="constrained")
    for ax,metric,label,mult in zip(axes,("total_return","annualized_sharpe","max_drawdown"),("Net total return (%)","Annualized Sharpe","Max drawdown (%)"),(100,1,100)):
        values=[original.loc[k,metric]*mult for k in ("rank_top5","original_equal_top5","equal_universe20")]+[random.loc[metric,"random_median"]*mult]
        bars=ax.bar(np.arange(4),values,color=["#b94b41","#d4a14e","#547b6b","#8eacbf"],width=.65)
        for bar,value in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,value+max(values)*.025,f"{value:.2f}",ha="center",fontsize=8)
        ax.set(xticks=np.arange(4),xticklabels=labels,ylabel=label,ylim=(0,max(values)*1.22))
        ax.grid(axis="y",alpha=.14)
    save(fig,"portfolio_scorecard")
    fig,axes=plt.subplots(1,2,figsize=(9.4,3.2),layout="constrained")
    rank=np.array([.35,.3466666667,.1733333333,.0866666667,.0433333333])
    axes[0].bar(np.arange(5)-.18,np.full(5,20),.34,label="Equal Top5",color="#8eacbf")
    bars=axes[0].bar(np.arange(5)+.18,100*rank,.34,label="Final rank weights",color="#b94b41")
    for bar,value in zip(bars,rank):axes[0].text(bar.get_x()+bar.get_width()/2,100*value+1,f"{100*value:.1f}",ha="center",fontsize=8)
    axes[0].set(xticks=np.arange(5),xticklabels=np.arange(1,6),xlabel="Predicted rank",ylabel="Target allocation (%)",ylim=(0,43),title="Concentration: top two receive 69.67%")
    axes[0].legend(fontsize=8)
    names=["baseline_top5","buffer_top7","inverse_volatility60","minimum_variance60"]
    for offset,seed in ((-.17,7),(.17,42)):
        values=[policies.loc[policies.strategy.eq(k)&policies.seed.eq(seed),'annualized_sharpe'].iloc[0] for k in names]
        axes[1].bar(np.arange(4)+offset,values,.32,label=f"seed{seed}",color=colors[seed])
    axes[1].set(xticks=np.arange(4),xticklabels=["Equal5","Buffer7","Inv.vol60","Min.var60"],ylabel="Annualized Sharpe",ylim=(0,3.9),title="2023 policy diagnostics: same stock scores")
    axes[1].legend(fontsize=8);axes[1].grid(axis="y",alpha=.16)
    save(fig,"portfolio_weighting")
