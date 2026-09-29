# Stock Ranking AI

> Risk-aware stock ranking with Multi-task Learning and Learning-to-Rank.

## Project Goal

This project builds a system that ranks **Top-K stocks at each trading date**. Rather than predicting the exact future closing price, it learns to place stocks with strong expected returns and reasonable expected risk at the top of the list.

This is an AI and Data Science research project. Results are evaluated on historical data only and **must not be treated as investment advice**.

## Key Design Decisions

- **MVP backbone:** a Shared Residual MLP over technical and cross-sectional features.
- **Primary objective:** LambdaRank or LambdaNDCG, directly optimizing Top-K ranking quality.
- **Auxiliary tasks:** future return forecasting, future volatility forecasting, and ordinal relevance prediction.
- **Ordinal branch:** CORAL loss for the ordered labels `0 < 1 < 2`.
- **Quadratic Weighted Kappa:** a required metric for the ordinal branch; soft-QWK loss is an ablation after the MVP is stable.
- **Model selection:** select configurations using validation `NDCG@10`; run final testing and backtesting only after the configuration is locked.

## Problem Definition

At trading date `t`, each stock `i` has a feature vector `x[i,t]`. The model produces:

| Output | Symbol | Meaning |
|---|---|---|
| Future return | `r_hat[i,t]` | Predicted return over the next `h` trading sessions |
| Future volatility | `v_hat[i,t]` | Predicted volatility over the next `h` trading sessions |
| Ranking score | `s_hat[i,t]` | Continuous score used to rank stocks on the same date |
| Ordinal relevance | `y_hat[i,t]` | Low, medium, or high relevance class |

The MVP uses `h = 5` trading sessions. Horizons of `10` and `20` sessions are evaluated after the benchmark is complete.

### Labels

- **Future return:** percentage change in adjusted closing price from `t` to `t + h`.
- **Future volatility:** standard deviation of daily returns from `t + 1` to `t + h`.
- **Risk-adjusted quality:** future return divided by `max(future volatility, volatility_floor)`.
- **Ordinal relevance:** percentile of risk-adjusted quality within the same date query:

```text
Bottom 20%  -> 0
Middle 60%  -> 1
Top 20%     -> 2
```

Each date is one **ranking query**. Pairwise and listwise ranking losses must only compare stocks within the same date.

## Model Architecture

```text
Features x[i,t]
      |
Input projection: Linear -> LayerNorm -> GELU -> Dropout
      |
Shared residual MLP encoder
      |
      +-- Return head         -> r_hat
      +-- Volatility head     -> v_hat
      +-- Ranking head        -> s_hat
      +-- CORAL ordinal head  -> P(y > 0), P(y > 1)
```

MVP configuration:

```text
Input D -> 256
Residual blocks: 256 -> 256 -> 128
Heads: 128 -> 64 -> 1
Dropout: 0.10
Optimizer: AdamW
Learning rate: 3e-4
Weight decay: 1e-4
Gradient clipping: 1.0
Early stopping: validation NDCG@10, patience 12
```

## Training Objective

```text
L_total = 0.20 * L_return
        + 0.15 * L_volatility
        + 0.50 * L_rank
        + 0.15 * L_ordinal
```

| Loss | Design |
|---|---|
| `L_return` | Huber loss between observed and predicted future return |
| `L_volatility` | Huber loss over log-volatility |
| `L_rank` | LambdaRank or LambdaNDCG computed within each date query |
| `L_ordinal` | CORAL cumulative binary cross-entropy |

`L_rank` is the central objective because the product output is a Top-K ranking. QWK does not replace LambdaRank: QWK measures agreement with ordinal labels, while LambdaRank directly optimizes ordering and emphasizes errors near the Top-K.

## Benchmark Plan

| ID | Model | Purpose |
|---|---|---|
| B0 | Random Top-K | Sanity floor |
| B1 | Momentum / risk-adjusted momentum | Technical heuristic |
| B2 | LightGBM return regressor | Strong tabular regression baseline |
| B3 | LightGBM LambdaRank | Strong Learning-to-Rank baseline |
| B4 | Return-only MLP | Neural baseline |
| B5 | Return + volatility MLP | Tests multi-task prediction value |
| B6 | Ranking-only MLP | Tests direct ranking value |
| P1 | Multi-task MLP + LambdaRank | Core model |
| P2 | P1 + CORAL ordinal branch | Proposed model |

## Evaluation Protocol

### Time-series split

Do not use random splits.

```text
Train:       2018-2022
Validation:  2023
Test:        2024-2025
```

Use expanding walk-forward validation. All scalers, feature transforms, label bins, and hyperparameters must be fitted or selected only from the corresponding training and validation partitions.

### Metrics

| Area | Metrics |
|---|---|
| Primary ranking | NDCG@5, NDCG@10, NDCG@20, Rank IC |
| Top-K quality | Precision@10, Hit Rate@10 |
| Ordinal task | QWK, macro F1, confusion matrix |
| Regression tasks | Return MAE/RMSE; volatility MAE/RMSE/correlation |
| Simulated portfolio | Annualized return, Sharpe ratio, maximum drawdown, turnover |

Backtesting is run only after model selection. Report sensitivity under transaction costs of 5, 10, and 20 basis points.

## Required Ablations

1. Remove the volatility head.
2. Remove the ranking loss.
3. Remove the ordinal branch.
4. Compare BPR pairwise loss with LambdaRank.
5. Compare ordinary cross-entropy with CORAL.
6. Compare CORAL with and without soft-QWK loss.
7. Compare the ranking-head score, risk-adjusted prediction score, and hybrid score.
8. Test horizons of 5, 10, and 20 days across bull, bear, and high-volatility market regimes.

## Data Contract

The data and feature team supplies a table or Parquet dataset with at least the following schema:

```text
date_id
ticker_id
feature_*                  # computed only from data available at or before date t
future_return
future_volatility
risk_adjusted_quality
relevance_label            # integer 0, 1, or 2
split                      # train / validation / test
```

Rules:

- No data leakage.
- All records sharing `date_id` form one ranking query.
- Date queries with fewer than 20 valid stocks are flagged or excluded by configuration.
- The team documents missing-value policy, universe selection, and price-adjustment rules.
- Never commit raw market data, secrets, API tokens, or large binary artifacts.

## Repository Structure

```text
.
├── configs/                 # YAML experiment configurations
├── data/
│   ├── raw/                 # Git-ignored
│   └── processed/           # Git-ignored
├── docs/                    # proposal, ADRs, and data dictionary
├── notebooks/               # EDA and result exploration
├── src/
│   ├── data/                # loading, validation, and splits
│   ├── features/            # feature-contract integration
│   ├── models/              # MLP, LightGBM baselines, and losses
│   ├── training/            # training loop, tuning, and walk-forward
│   ├── evaluation/          # ranking metrics, backtesting, and ablations
│   └── utils/
├── tests/
└── README.md
```

## Team Workflow

| Area | Owner | Responsibility |
|---|---|---|
| Data | Data teammate | Collection, cleaning, adjusted prices, and quality checks |
| Features | Feature teammate | Technical/cross-sectional features and label generation |
| Model | Model owner | Architecture, losses, optimization, and experiment configurations |
| Evaluation | Shared | Walk-forward evaluation, ablations, backtesting, and figures |
| Documentation | Shared | Data dictionary, experiment log, design decisions, and final report |

### Git Workflow

1. Do not commit directly to `main`.
2. Use branch names such as `feat/data-contract`, `feat/features-v1`, `feat/multitask-mlp`, `exp/lambdarank-vs-bpr`, and `fix/...`.
3. Keep each pull request scoped to one clear objective.
4. Model pull requests must include the configuration, seed, dataset version, and validation metrics.
5. Merge after at least one review and passing minimum tests.
6. Never commit market data, model checkpoints, API keys, or `.env` files.

## Six-week Roadmap

| Week | Milestone |
|---:|---|
| 1 | Data contract, grouped-date dataset, and NDCG/Rank IC/QWK metrics |
| 2 | Return-only MLP and return-volatility multi-task baseline |
| 3 | Ranking head, BPR, LambdaRank, and date-grouped batching |
| 4 | CORAL ordinal head, QWK evaluation, and hybrid score |
| 5 | Hyperparameter tuning, loss weighting, and multi-seed validation |
| 6 | Walk-forward testing, ablations, backtesting, and reporting figures |

## Definition of Done

- A reproducible pipeline from processed data to Top-K output.
- B0-B6 and P1-P2 run under the same evaluation protocol.
- A report including NDCG@10, Rank IC, QWK, Top-10 return, Sharpe ratio, drawdown, and turnover.
- Ablations for the volatility head, ranking loss, ordinal branch, and BPR versus LambdaRank.
- Results reported as mean and standard deviation across at least three random seeds.
- All conclusions remain limited to historical evaluation and are not investment advice.

## Getting Started

```bash
git clone <repository-url>
cd stock-ranking-multitask-ltr
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

See [`configs/multitask_mlp.yaml`](configs/multitask_mlp.yaml) for the first experiment configuration.
