# Stock Ranking with GRU and Transformer

**Stock ranking through temporal and cross-sectional representations, from data preparation and model training to portfolio backtesting.**

A course project for **Programming for Artificial Intelligence and Data Science — CO3135**, Group 10, class CC01, semester HK261, Ho Chi Minh City University of Technology — Vietnam National University, Ho Chi Minh City. Instructor: **Trần Huy**.

This project implements a research pipeline for 20 US stocks: data collection and cleaning, feature engineering, time-aware target construction, GRU–Transformer training, stock ranking, and portfolio backtesting with transaction costs. The framework supports multi-task learning with return, volatility, and learning-to-rank (LTR) heads; **the selected final model uses both encoders with a single return-prediction head**.

| Highlight | Configuration / recorded result |
|---|---|
| Data | 20 US stocks, 47 features, XNYS trading calendar |
| Final model | Parallel GRU + Transformer, 598,017 parameters, one return head |
| Lookback / prediction horizon | 20 / 20 trading sessions |
| Checkpoint selection | 2023 validation, **q NDCG@10 = 0.64022** |
| Portfolio | Top 5 by predicted return, rank-based allocation, rebalanced every 20 sessions |
| Continuous backtest | 2 Jan 2024–31 Aug 2026, **net total return +216.50%**, Sharpe **1.452**, maximum drawdown **30.07%** |

These results apply to the original rebalance calendar and a fixed stock universe. The evaluation periods had already been inspected during development; the findings are exploratory and do not establish performance on a newly untouched holdout. The [limitations](#limitations) section discusses evidence on calendar sensitivity and risk.

**Key resources:** [Report PDF](reports/p4ai_ds_group10_report.pdf) · [Final configuration](configs/final/us47_ndcg64_top5_rank.json) · [Model selection decision](docs/decisions/016_final_model_and_strategy.md) · [Experimental evidence](reports/evidence/)

## Contents

- [1. Problem and Workflow](#problem)
- [2. Data and Features](#data)
- [3. Architecture and Training](#model)
- [4. Portfolio Strategy](#portfolio)
- [5. Results and Experiments](#results)
- [6. Repository Structure](#structure)
- [7. Installation](#installation)
- [8. Running Inference and Backtests](#running)
- [9. Data Preparation and Training](#training)
- [10. Testing and Report Reproduction](#verification)
- [11. Limitations and Future Work](#limitations)
- [12. Team and Contributions](#team)

<a id="problem"></a>
## 1. Problem and Workflow

At the close of session `t`, the model receives historical features and current snapshots for eligible stocks, predicts future returns, and ranks the stocks by relative attractiveness. The portfolio buys the highest-ranked stocks at the next session's opening price.

A **query** is the complete cross-section for one date. Batching by query ensures that attention, labels, and ranking metrics operate on stocks observed on the same date.

[![Stock ranking research pipeline: eight stages from data collection to portfolio evaluation](docs/assets/research-workflow.png)](docs/assets/research-workflow.svg)

Both target construction and backtesting use the same **adjusted-open proxy**:

```text
P*(t, i) = Open(t, i) × AdjClose(t, i) / Close(t, i)
r(t, i)  = log(P*(t + h + 1, i) / P*(t + 1, i)), with h = 20
```

Signals use only information available through `t`; the earliest execution is at the open of `t+1`. Samples whose labels end beyond their split boundary are purged. **Input masks are independent of label masks**, so inference does not exclude a date or stock solely because future data are insufficient to construct its label.

<a id="data"></a>
## 2. Data and Features

### Universe and Coverage

The retained US panel covers **2 Jan 2020–31 Aug 2026**, with **1,674 sessions** and **33,480 ticker–session rows**:

```text
AAPL  ADBE  AMD   AMGN  AMZN  AVGO  COST  CSCO  GOOG  GOOGL
INTC  ISRG  META  MSFT  NFLX  NVDA  PEP   QCOM  SBUX  TSLA
```

`47` in configuration names denotes the **number of features**, not the number of stocks. GOOG and GOOGL are two share classes of the same company. Vietnamese market data are included in the EDA workflow but are not used in the final model or backtest.

| Split | Period | Valid labeled queries |
|---|---|---:|
| Train | 2020–2022 | 655 |
| Validation | 2023 | 229 |
| Test, as named in the configuration | 2024–2025 | 481 |
| Reserve, as named in the configuration | Jan–Aug 2026 | 145 |

The names `test` and `reserve` identify configuration partitions; both periods had been inspected during development. Labeled query counts are smaller than inference session counts because labels require a complete future horizon. The continuous 2024–Aug 2026 backtest uses **668 input-only sessions**.

### Final 47-Feature Input

| Branch | Group | Count | Description |
|---|---|---:|---|
| Temporal | T01–T10 | 10 | 1/5/20-session log returns, volatility, traded value, volume ratio, distance from MA20, intraday range, candle body, and drawdown |
| Snapshot | C01–C10 | 10 | Returns, risk, and trading activity, standardized or expressed relative to same-date peers / the market |
| Snapshot | G01–G02 | 2 | Return dispersion and the proportion of stocks with positive returns |
| Snapshot | 25 selected U features | 25 | Momentum, sector/market context, risk, technical indicators, breadth, market capitalization, and earnings yield |

The exact feature list and order are recorded in the [final configuration](configs/final/us47_ndcg64_top5_rank.json) and [final feature catalog](reports/evidence/final_feature_catalog.csv). Formulas are documented in the [feature reference](docs/Stock_Ranking_Features_Formulas.md).

The pipeline produces 48 base features. The final model excludes **U60 — relative ROE** because the positive-equity rule leaves one stock without a usable ROE series. Raw OHLCV columns may be present in the Parquet file without being included in the model inputs. P-type OHLCV channels and R-type percentile-rank channels belong only to the input-expansion experiments.

### Data Quality and Availability Controls

- Align sessions to the XNYS calendar and track missing sessions, invalid prices, and OHLCV conflicts through explicit quality flags.
- Use SPY for market context and five sector ETFs as sector proxies; these proxies are not a complete historical GICS membership database.
- Join SEC information by availability date: a filing becomes usable on the first trading session **after** its filing date. EPS-TTM and share counts are aligned to the same split basis as the price data.
- Retain raw share counts and conflict-resolution audits; CSV row order is not treated as evidence of publication order.
- Fit model input/target z-scores on training data and save the transforms for replay verification. The final input fit interval is 31 Mar 2020–30 Nov 2022.

Feature generation includes a separate C-type scaling step with a recorded preparation interval of 2018–2022. This is distinct from the model's fold-specific z-scores. Earlier research folds reuse the prepared feature table, so the entire upstream pipeline should not be described as independently reconstructed point-in-time data for every fold.

<a id="model"></a>
## 3. Architecture and Training

### Parallel Encoders with One Return Head

```mermaid
flowchart TD
    T["Temporal: B × 20 stocks × 20 sessions × 10 features"] --> G["GRU: 2 layers, hidden 128"]
    S["Snapshot: B × 20 stocks × 37 features"] --> P["Linear: 37 → 128"]
    P --> X["Transformer: 2 blocks, 8 heads, FF 512"]
    G --> F["Separate LayerNorms → concat 256 → Linear 128 → GELU → dropout"]
    X --> F
    F --> H["Return MLP: 128 → 64 → 32 → 1"]
    H --> R["Inverse-transform → sort predicted return → Top 5"]
```

The GRU shares parameters across tickers and reads each stock's history chronologically. The Transformer applies attention across stocks **within the same date**, without attention between queries or ticker positional encoding. The two embeddings are aligned by ticker before fusion and prediction through a shared head.

| Component | Final setting |
|---|---|
| Class / branch mode | `MultitaskRankingModel` / `parallel` |
| Temporal / snapshot features | 10 / 37 |
| GRU | 2 layers, hidden size 128 |
| Transformer | 2 blocks, d_model 128, 8 heads, feedforward 512 |
| Fusion / head | Concat 256 → 128; MLP 128 → 64 → 32 → 1 |
| Dropout / parameter count | 0.1 / 598,017 |
| Output | Standardized horizon log return, shape `[B, 20, 1]` |

The repository name reflects the initial multi-task research direction. The framework continues to support return, log-volatility, and LTR heads, along with GRU-only / Transformer-only configurations. The final weights do not include active volatility or LTR heads; the Transformer remains part of the return-prediction model.

### Final Training Procedure

1. **Self-supervised pretraining on training data:** masked-current-feature reconstruction with a 30% mask ratio. Temporary decoders train both encoders without future-return labels. An internal chronological split uses 524 training and 131 validation queries; SSL epoch 18 is selected.
2. **Supervised fine-tuning:** jointly optimize the encoders, fusion module, and return head using Huber loss on standardized returns; neither encoder is frozen.
3. **Checkpoint selection:** select by validation **q NDCG@10**; complete 15 supervised epochs and retain epoch 10.

| Setting | Value |
|---|---|
| Seed / batch size | 7 / 32 complete-date queries |
| SSL | Maximum 20 epochs, patience 5, LR `1e-3`, weight decay `1e-4` |
| Supervised loss | Huber, delta 1; return weight 1, volatility/LTR weights 0 |
| Optimizer | AdamW |
| Encoder LR / fusion-head LR | `3e-5` / `3e-4` |
| Weight decay / gradient norm cap | `1e-4` / 1 |
| Fine-tuning budget | Maximum 20 epochs, patience 5, minimum delta 0 |
| Additional losses / weight averaging | Not used in the final model |

`q` is realized return divided by realized horizon volatility subject to a train-only floor; relevance is the ascending dense rank of `q` minus 1, with linear gain. This defines the ranking evaluation labels. Final inference sorts **predicted returns** without dividing by predicted volatility. The **NDCG cutoff of 10** selects the checkpoint, while the **portfolio Top 5** determines the investment basket.

<a id="portfolio"></a>
## 4. Portfolio Strategy

The authoritative portfolio configuration is [us_top5_h20_rank_final.json](configs/backtest/us_top5_h20_rank_final.json).

| Rule | Setting |
|---|---|
| Signal | Descending predicted horizon log return; ticker names resolve exact ties |
| Positions / initial capital | Top 5 / 100,000 monetary units |
| Holding / rebalance interval | 20 / 20 sessions, one active cohort |
| Allocation | Geometric rank decay `0.5`, per-position cap of `35%` at rebalance |
| Execution | Signal after close `t`, execution at adjusted open `t+1` |
| Costs per side | Commission 5 bps + slippage 5 bps |
| Retained positions | Net changes in share quantities before charging costs |
| Constraints | Long-only, unlevered, fractional shares; cash earns no interest |
| Across calendar years | Carry capital, holdings, and rebalance phase without annual resets |
| End of evaluation | Liquidate all holdings in the final session, including cohorts held for fewer than 20 sessions |

After applying the cap and redistributing the remaining capital proportionally, target weights by rank are:

| Rank | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Target weight | 35.0000% | 34.6667% | 17.3333% | 8.6667% | 4.3333% |

The first two positions account for approximately **69.67%** of the portfolio at rebalance. The cap is not enforced continuously as prices cause weights to drift. Model weights and transforms remain frozen throughout evaluation; there is no annual retraining or checkpoint reselection.

<a id="results"></a>
## 5. Results and Experiments

### Ranking Quality on 2023 Validation Data

| Metric | Final model | Expected random ordering |
|---|---:|---:|
| q NDCG@10 | 0.64022 | 0.60916 |
| q NDCG@5 | 0.59014 | 0.54336 |
| Full q Spearman IC, reference labels | +0.04147 | 0 |
| q Spearman IC@10, reference labels | +0.09885 | 0 |

The retained block-bootstrap interval for the NDCG difference includes zero. The difference in mean scores therefore does not establish a reliable ranking advantage over random ordering. See the [ranking table](reports/latex/tables/final_ranking.tex) and the report's experimental section for the evaluation protocol.

### Continuous Backtest: 2 Jan 2024–31 Aug 2026

The strategies below use the same universe and price/cost conventions. Sharpe ratios are annualized; drawdown is reported as a positive loss magnitude, with lower values indicating better outcomes.

| Strategy | Net total return | Sharpe | Maximum drawdown |
|---|---:|---:|---:|
| **Model — rank-weighted Top 5, final** | **+216.50%** | **1.452** | **30.07%** |
| Model — equal-weighted Top 5 | +139.76% | 1.301 | 27.22% |
| Equal 20 — rebalance every 20 sessions | +98.62% | 1.337 | 24.40% |
| Equal 20 — buy-and-hold | +92.94% | 1.198 | 26.32% |
| Random Top 5 — median of each metric | +80.36% | 0.958 | 28.03% |

The final strategy ends with **316,500.13** in NAV from initial capital of 100,000. Its CAGR under the 252-session annualization convention is **54.54%**. The +216.50% total return covers the entire evaluation period, not one year. Random medians are calculated separately for each metric and do not describe a single representative portfolio.

Across **10,000 random Top 5 paths**, using master seed `20261125` and matched rank allocation and costs, the final strategy exceeds **97.90%** of paths in return and **90.90%** in Sharpe, but only **34.22%** in drawdown quality. The random baseline samples a permutation at each signal, with no repeated stock within one selection; stocks may recur at subsequent rebalances.

### Sensitivity to the First Signal Date

| First-signal offset | Model return | Median random return | Random paths exceeded by the model in return |
|---|---:|---:|---:|
| 0 sessions | +216.50% | +80.36% | 97.90% |
| 5 sessions | +116.41% | +77.64% | 75.88% |
| 10 sessions | +86.14% | +74.12% | 59.07% |
| 15 sessions | +70.78% | +66.68% | 53.71% |

The return advantage falls sharply when the phase changes. In an independently reset 2025 backtest, the model returns +16.14%, below Equal 20 (+26.82%) and the random median (+23.00%). Independently reset annual returns must not be compounded as a substitute for the continuous portfolio result.

### Research Directions Evaluated

| Experiment group | Scope / main finding |
|---|---|
| Horizon and lookback | Compare 5/10/20-session horizons; supervised evaluation supports final L20/H20. Initial EDA favors 5 sessions under its own criteria |
| Encoders / task heads | 12 combinations of parallel, GRU-only, and Transformer-only models with three heads or individual heads; this protocol favors parallel return-only |
| SSL, fine-tuning, and seeds | Compare initialization, learning rates, freezing policies, and seeds; lower training loss does not guarantee better validation ranking |
| Output fusion | Combine ranks from independent networks; this does not replace concatenation fusion in the final model |
| Objectives and weight averaging | Return-ranking, soft Spearman, tail-weighted Huber, and EMA/SWA show no consistent improvement across folds |
| Input ablation | 16 runs: base47 / OHLCV52 / ranks57 / both62, two folds and two seeds; base47 wins under mean q NDCG@10 |
| Portfolio robustness | Equal-weight, buy-and-hold, random portfolios, costs, phase shifts, and annual diagnostics |

Results are traceable to the [report evidence](reports/evidence/), [LaTeX tables](reports/latex/tables/), and [decision log](docs/decisions/). Historical experiments have their own protocols and run IDs; their scores should not be conflated with those of the final checkpoint.

<a id="structure"></a>
## 6. Repository Structure

```text
stock-ranking-multitask-ltr/
├── configs/
│   ├── data/                     # Data sources, universe, feature IDs, splits
│   ├── experiments/              # Experiment protocols and plans
│   ├── backtest/                 # Costs and portfolio rules
│   └── final/                    # Selected model and strategy specification
├── src/
│   ├── crawl_data/               # Configuration-driven data collection
│   ├── merge_raw_data.py         # Raw-source consolidation
│   └── stock_ranking/
│       ├── data/                 # Targets, splits, transforms, dataset, loaders
│       ├── features/             # Feature engineering, external sources, schemas
│       ├── models/               # GRU, Transformer, fusion, configurable heads
│       ├── losses/               # Regression, ranking, multi-task, Spearman
│       ├── training/             # SSL, trainer, validation, checkpoints, experiments
│       ├── inference/            # Frozen prediction and rank postprocessing
│       ├── evaluation/           # NDCG and rank correlation
│       └── backtesting/          # Allocation, accounting, metrics, random baseline
├── notebooks/eda/                # Data preparation and horizon selection
├── scripts/                      # Data preparation, training, backtest, report CLIs
├── tests/{unit,integration}/     # Contract and pipeline tests
├── data/{raw,interim,external,processed}/
├── artifacts/                    # Checkpoints, run histories, backtests, bundles
├── reports/
│   ├── p4ai_ds_group10_report.pdf
│   ├── latex/                    # Report sources, tables, and figures
│   └── evidence/                 # Retained CSV/JSON evidence
├── docs/                         # Feature formulas, guides, and decision logs
├── pyproject.toml
├── requirements.txt
└── requirements-modal.txt
```

`data/` and large outputs in `artifacts/` are excluded by `.gitignore`. A standard Git clone must be supplemented with the datasets and model bundle to run inference/backtesting. Materials in `docs/legacy/`, `configs/legacy/`, and the proposals describe earlier stages; the final configuration and report take precedence for final results.

<a id="installation"></a>
## 7. Installation

**Python 3.10+** is required by `pyproject.toml`. The report records a local CPU environment with Python 3.13.1, PyTorch 2.8.0, NumPy 2.3.2, and pandas 2.3.2. `requirements.txt` lists dependencies; it is not a lockfile for the complete historical environment.

From the repository root, run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. Environment-variable assignments in the examples below use Bash/Zsh syntax. In PowerShell, set `$env:OMP_NUM_THREADS="1"` and `$env:MKL_NUM_THREADS="1"` before running Python.

Core libraries include PyTorch, NumPy, pandas, PyArrow, exchange-calendars, and Matplotlib. The full requirements also support data collection, notebooks, and additional experiments. A CPU is sufficient for tests and replay; Modal provides an option for GPU training.

### Required Data and Model Assets

| Path | Purpose |
|---|---|
| `data/interim/US_cleaned.parquet` | Cleaned prices for target construction and backtesting |
| `data/processed/features/US_features.parquet` | Prepared feature table |
| `data/processed/features/feature_manifest.json` | Source and feature-preparation metadata; uploaded by the Modal runner |
| `artifacts/selected/us47-final-ndcg64-top5-rank-20261125/` | Final bundle containing the model, preprocessing assets, and policy |

If you receive `us47-final-ndcg64-top5-rank-20261125.zip`, extract it into the following structure:

```text
artifacts/selected/us47-final-ndcg64-top5-rank-20261125/
├── models/model/best.pt
├── models/model/data/             # config, splits, input transforms, schema
├── strategy.json
├── backtest_config.json
└── final_config.json
```

Keep the complete `models/model/data/` directory beside the checkpoint. The model-loading API accepts the `.pt` file, while backtesting also requires preprocessing files to reconstruct and verify the data. The ZIP does not contain market datasets. The repository does not currently specify a public download URL for these inputs; use the artifacts supplied by the team.

<a id="running"></a>
## 8. Running Inference and Backtests

Run all commands from the directory containing `pyproject.toml`, with `.venv` activated. Choose a new output directory for each run; experiment scripts deliberately refuse to overwrite an existing directory.

### 8.1. Verify the Final Checkpoint

```bash
python - <<'PY'
import hashlib
import json
from pathlib import Path
from stock_ranking.training import load_checkpoint

config = json.loads(Path("configs/final/us47_ndcg64_top5_rank.json").read_text())
path = Path(config["checkpoint"]["path"])
assert hashlib.sha256(path.read_bytes()).hexdigest() == config["checkpoint"]["sha256"]
predictor = load_checkpoint(path, map_location="cpu")
print("Branch:", predictor.model.branch_mode)
print("Heads:", list(predictor.model.heads))
print("Parameters:", sum(p.numel() for p in predictor.model.parameters()))
print("Lookback:", predictor.manifest.feature_schema.lookback)
print("Horizon:", predictor.manifest.horizon)
PY
```

Expected values: `parallel`, `['return']`, `598017`, lookback `20`, horizon `20`. Final checkpoint SHA-256:

```text
a24c3e147fb515aed21161056bb2f71e10009207e8678aa4abc3a804f6090706
```

### 8.2. Predict from Prepared Data

The following example restores the checkpoint's dataset configuration and training dates, then predicts the first batch of the `test` split using an input-only source:

```python
import json
from pathlib import Path
from stock_ranking.data import load_ranking_data
from stock_ranking.training import load_checkpoint

bundle = Path("artifacts/selected/us47-final-ndcg64-top5-rank-20261125")
model_dir = bundle / "models/model"
predictor = load_checkpoint(model_dir / "best.pt", map_location="cpu")
saved_config = json.loads((model_dir / "data/config.json").read_text())
saved_splits = json.loads((model_dir / "data/splits.json").read_text())
data = load_ranking_data(
    "configs/data/us_47_h5.json",
    dataset_overrides=saved_config,
    signal_dates={"train": saved_splits["train"]["signal_dates"]},
)
batch = next(data.prediction_source("test").iter_batches())
rankings = predictor.predict(
    batch.inputs, batch.metadata, feature_schema=data.feature_schema,
)
for query in rankings[:1]:
    print(query.signal_date, query.status)
    for item in query.items[:5]:
        print(item.final_rank, item.ticker, item.predicted_return_log_h)
```

`predicted_return_log_h` is the inverse-transformed **horizon log return**. `load_checkpoint()` does not convert raw OHLCV into tensors; data preparation is responsible for feature order, history, dtype, and input scaling.

The filename `configs/data/us_47_h5.json` is historical: its defaults are L60/H5. Replay commands read the **saved dataset configuration in the bundle** to restore the final model's **L20/H20** settings. Do not interpret final results using the L60/H5 defaults.

### 8.3. Backtest a Single Split

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/backtest_model.py \
  --checkpoint final=artifacts/selected/us47-final-ndcg64-top5-rank-20261125/models/model/best.pt \
  --config configs/backtest/us_top5_h20_rank_final.json \
  --data-config configs/data/us_47_h5.json \
  --split test \
  --output artifacts/backtests/readme-final-test
```

`--split test` covers **2024–2025** only, excluding the 2026 reserve period, so it does not directly reproduce the full-period +216.50% result. Change the split to `validation` or `reserve` to examine those partitions separately.

Outputs include `comparison.csv`, `equity_and_drawdown.png/.pdf`, and the following files within each strategy directory:

- `daily.csv`, `daily_gross.csv`: session-level NAV, cash, and exposure, after / before costs.
- `trades.csv`, `positions.csv`, `cohorts.csv`, `events.csv`: transaction history and account state.
- `metrics.json`: net/gross metrics and portfolio configuration.
- `predictions.csv`, `signal_coverage.csv`: model predictions and signal coverage.

The runner also exports equal-weight universe and buy-and-hold benchmarks.

### 8.4. Reproduce the Full Period and Random Baseline

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/backtest_random_baseline.py \
  --plan configs/experiments/us47_final_random_baseline.json \
  --output artifacts/backtests/readme-final-random
```

This command replays the final model over 2024–Aug 2026 and evaluates 10,000 random paths, phase offsets, and annual diagnostics. The model, scalers, and checkpoint selection remain unchanged. Outputs include `comparison.csv`, `benchmarks.csv`, `locked_plan.json`, model NAV, random metrics / paths, and reference-engine audits.

In addition to the bundle and the two data tables, this script requires the retained reference NAV file:

```text
artifacts/backtests/us47-original-ndcg64-multiyear-20261125/
  continuous_2024_2026_aug/rank_top5/daily.csv
```

If the reference run is unavailable, regenerate it with the command below, **provided that the source bundle** `artifacts/selected/us47-return-only-top5-20261124/` is also available with its checkpoint, manifests, backtest configuration, and preprocessing assets:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/backtest_original_ndcg64.py \
  --output artifacts/backtests/us47-original-ndcg64-multiyear-20261125
```

If the reference directory already exists, use the supplied artifacts or select a new output for a separate verification run; do not overwrite the original run. The random-baseline script reads the fixed reference path from the final configuration.

<a id="training"></a>
## 9. Data Preparation and Training

### From Raw Data to Model Inputs

1. Configure tickers in [tracked_stocks.jsonc](configs/tracked_stocks.jsonc), run `python src/crawl_data/crawl_stock.py`, and follow the command-line prompts. See the [data collection guide](src/crawl_data/README.md).
2. Prepare benchmark/sector prices and SEC snapshots according to the [external feature configuration](configs/data/us_external_features.json). `python scripts/prepare_us_external_features.py --download` downloads/caches SEC facts; rerun without `--download` to rebuild from the cache. The script requires the corresponding ETF price sources and does not replace the full data-collection workflow.
3. Run [01_data_preparation.ipynb](notebooks/eda/01_data_preparation.ipynb), followed by [02_horizon_selection.ipynb](notebooks/eda/02_horizon_selection.ipynb), in the same environment. The first notebook consolidates raw CSVs, cleans the data, and exports feature tables; the second performs horizon EDA. See the [EDA guide](notebooks/eda/README.md) and [feature pipeline](docs/FEATURE_PIPELINE.md).
4. Check the data contract using the script below. This smoke test uses the **default L60/H5 configuration** and one training step on a small batch; it does not reproduce the final model:

```bash
python scripts/prepare_us47_dataset.py \
  --config configs/data/us_47_h5.json \
  --output-dir data/processed/datasets/readme-smoke \
  --smoke-test
```

Newly downloaded prices and financial data may contain provider revisions. To reproduce the report's tables, use retained data snapshots and verify provenance rather than assuming a fresh download will produce identical results.

### Local Training through the Python API

The following example uses return-only prediction, L20/H20, seed 7, and optimizer settings corresponding to the final model, based on the existing experiment configuration:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python - <<'PY'
from stock_ranking.training.experiment import run_experiment

run_experiment(
    "configs/experiments/us47_modal_pretrain.json",
    "artifacts/local/readme-return-only",
    device="cpu",
    branch_mode="parallel",
    head_mode="return",
    seed_override=7,
    dataset_overrides={"lookback": 20, "horizon": 20},
    training_overrides={"patience": 5},
    selection_metric_override="ndcg",
)
PY
```

Set `device="cuda"` when CUDA is available. The runner trains and validates without automatically evaluating test/reserve data. It saves the resolved configuration, preprocessing assets, SSL / supervised histories, and checkpoints. For comparisons of fine-tuned models, use `best_finetuned.pt` and verify a positive epoch; epoch 0 is a diagnostic of the initialized head.

This performs **a new training run with corresponding settings**; it does not guarantee tensor-level identity or the same selected epoch as the historical artifact. `configs/final/...json` is a consolidated model-and-strategy specification with a different schema from experiment configurations; do not pass it directly to `run_experiment()`. Reproduction of the report's results should begin with the retained checkpoint.

### GPU Training on Modal

```bash
python -m pip install -r requirements-modal.txt
python -m modal setup
python -m modal run scripts/train_modal.py --variant pretrain --epochs 20
```

The runner specifies a T4 GPU, remote Python 3.11, a separate dependency environment, and a persistent volume. It uploads local source/data and downloads artifacts to `artifacts/modal/`. A configured Modal account with sufficient quota / credits is required.

The `pilot`, `deep`, and `pretrain` variants are historical experiment presets. The `--variant pretrain` command above runs its preset; it does not automatically apply the final model's return-only head, seed 7, or L20/H20 settings. Sweep, ablation, and job-plan options are defined in [train_modal.py](scripts/train_modal.py).

<a id="verification"></a>
## 10. Testing and Report Reproduction

### Software Tests

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
```

Alternatively, run a specific test group:

```bash
python -m pytest tests/unit -q
python -m pytest tests/integration -q
```

The [audit retained at report finalization](reports/final_audit.json) records **451 tests passed**. Coverage includes ticker/feature alignment, masks, configurable heads, gradient paths, future-data invariance, checkpoint round trips, next-open execution, costs, retained-share netting, and continuous annual attribution. These checks support software correctness, not investment profitability.

### Bundle Verification

The retained replay audit for the final bundle is located at `artifacts/selected/us47-final-ndcg64-top5-rank-20261125/replay_audit.json`. The ZIP was extracted, the model reloaded, and the portfolio backtested using fresh predictions. Weights matched bitwise, with a maximum NAV error of approximately `5.82e-11` on initial capital of 100,000.

To package and verify a new copy, provide the source bundle and original backtest run described in Section 8.4:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/package_final_strategy.py \
  --config configs/final/us47_ndcg64_top5_rank.json \
  --output artifacts/selected/readme-final-verification
```

`strategy.json` describes the policy and portable references within the bundle; it is not a weights file accepted by `load_checkpoint()`. The checkpoint does not currently store optimizer/RNG state for exact training resumption.

### Report

Read the [report PDF](reports/p4ai_ds_group10_report.pdf), or compile the retained sources using **Tectonic** or **latexmk + pdfLaTeX**:

```bash
make -C reports/latex pdf
```

The generated file is `reports/latex/build/main.pdf`. Compilation uses retained figures/tables and does not require retraining. To regenerate empirical assets from retained experiments:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/prepare_final_report_assets.py \
  --report-dir reports --status "final report"
```

This step requires the complete original experiment artifacts, rewrites assets/evidence in `reports/`, and does not train new models. Consult the [evidence manifest](reports/evidence_manifest.json) to verify provenance.

### Troubleshooting

| Symptom | What to check |
|---|---|
| `ModuleNotFoundError: stock_ranking` | Activate the correct `.venv` and run `python -m pip install -e .` from the repository root |
| Missing `.parquet`, checkpoint, or preprocessing JSON files | Supply the datasets and complete bundle; Git does not download these automatically |
| Schema, lookback, or transform mismatch | Use the saved dataset configuration and preprocessing beside the checkpoint; the final model uses L20/H20 |
| `FileExistsError` during an experiment/backtest | Choose a new output directory |
| Insufficient full-schema queries in EDA | Check external sources and U60; the final schema uses 47 features rather than all 48 |
| Results differ from +216.50% | Check the full continuous period, checkpoint hash, rank weights, costs, and phase; a single split covers a different evaluation period |

<a id="limitations"></a>
## 11. Limitations and Future Work

- **Selection effects:** validation was reused and later periods were inspected during development. Random tails and bootstrap intervals do not adjust for the entire model/strategy search process.
- **Limited universe:** the fixed 20-stock universe is concentrated in technology/growth stocks and includes two share classes of one company; survivorship and historical membership bias remain concerns.
- **Calendar dependence:** the return advantage moves toward the middle of the random distribution when the phase shifts by 10–15 sessions, and performance varies across years.
- **Concentration risk:** the final strategy has higher drawdown and volatility than Equal 20 despite its higher total return under the original calendar.
- **Execution assumptions:** the adjusted-open proxy, fractional shares, and fixed basis-point costs do not model liquidity, market impact, taxes, or an actual corporate-action ledger.
- **Data and statistical constraints:** labeled queries are limited, 20-session outcomes overlap, and upstream feature preparation and provider revisions constrain point-in-time interpretations.

The next priority is to lock the checkpoint, universe policy, metrics, costs, and rebalance schedule before evaluating a genuinely new period; assess multiple phases under a prespecified protocol; and expand the point-in-time universe and execution model. Further comparisons of scratch/SSL initialization, objective alignment, or renewed pretraining for expanded inputs should follow. The project currently provides a research pipeline through CLI/config/checkpoint workflows; it does not deploy an investor dashboard or broker order-execution integration.

<a id="team"></a>
## 12. Team and Contributions

| Team member | Student ID | Contribution |
|---|---|---|
| **Nguyễn Nhật Nam** | **2352778** | **Contributed throughout the entire project lifecycle**, from data preparation, methodology, and model development to training, evaluation, backtesting, and completion of the report / documentation |
| Trương Hoàng Phú | 2352924 | Contributed to the shared data workstream, covering stock-data collection and consolidation, cleaning and organization of raw records, and preparation of consistent datasets for exploratory analysis, feature engineering, and downstream model development |
| Nguyễn Ngọc Cát Hà | 2352288 | Contributed to the shared data workstream, including collecting and organizing source data, reviewing missing or inconsistent observations, supporting data cleaning and preprocessing, and preparing the data used in exploratory analysis and model-input construction |
| Phạm Viết Hào | 2352297 | Contributed to the shared data workstream, including consolidation of market-data sources, checks of record consistency and time alignment, preparation of cleaned data tables, and support for the feature-preparation and exploratory-analysis workflow |
| Nguyễn Tấn Khoa | 2352576 | Responsible for the backtesting workstream, covering portfolio simulation and rebalancing rules, transaction-cost assumptions, benchmark comparisons, and assessment of returns, Sharpe ratios, and drawdowns; contributed to reviewing backtest outputs and presenting the portfolio-evaluation results |

The assignments describe each member's primary contribution, with Nguyễn Nhật Nam participating throughout the full workflow. Full names and student IDs are cross-checked against the [team list in the report](reports/latex/frontmatter/members.tex).

Data responsibilities were shared by Trương Hoàng Phú, Nguyễn Ngọc Cát Hà, and Phạm Viết Hào. Their descriptions summarize collaborative work within the data pipeline rather than exclusive ownership of individual components.

### References and Transparency

Academic sources informing the methods and feature families are listed in the [report bibliography](reports/latex/backmatter/references.tex). All performance figures in this README come from the project's experiments, not from the results of those publications.

As disclosed in the report's provenance section, the team used an AI coding assistant to support implementation, artifact organization, documentation, and consistency checks. The authors remain responsible for the content and its interpretation. See [Provenance and Research Integrity](reports/latex/appendices/d-contributions-and-provenance.tex).

The repository does not currently include a `LICENSE` file. Terms for reusing the code and data should be confirmed with the authors and must respect the applicable data-source terms.
