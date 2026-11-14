# Data Contract

## Data Grain

Within one market, each record represents one `(date_id, ticker_id)` pair. When markets are stored together, the unique key is `(market, date_id, ticker_id)` and a ranking query is one `(market, date_id)`. Never combine US and VN into the same query. Ranking loss, NDCG, and Rank IC must be computed within that query. Run each market's training/validation source separately.

## Required Columns

| Column | Type | Contract |
|---|---|---|
| `market` | string | Market identifier when multiple markets are stored together |
| `date_id` | date/string | Decision date `t` |
| `ticker_id` | string | Stable stock identifier in the dataset |
| `feature_*` | float | The 48 documented Feature IDs (`Txx`, `Cxx`, `Gxx`, `Uxx`), computed only from information available at or before `t`; tensor selection/order comes from FeatureSchema |
| `future_return` | float | Return from `t` to `t+h` |
| `future_volatility` | positive float | Daily-return volatility from `t+1` to `t+h` |
| `risk_adjusted_quality` | float | `future_return / max(future_volatility, floor)` |
| `relevance_label` | integer in `{0, 1, 2}` | Date-query percentile label |
| `split` | string | `train`, `validation`, or `test` |

## Validation Rules

- `(market, date_id, ticker_id)` must be unique across combined tables.
- No feature may use information later than `date_id`.
- Training, validation, and test periods must not overlap in time.
- `relevance_label` must be computed within each date query, not globally.
- Queries with fewer than 20 valid stocks must be flagged or excluded according to configuration.

## Feature implementation

See the [Stock Ranking Feature Catalog](Stock_Ranking_Features_Formulas.md) for the meaning and formula of each feature.

See [FEATURE_PIPELINE.md](FEATURE_PIPELINE.md) for formula choices, optional external
tables, train-only scaling, missing-value policy, and the ModelInputs boundary.
The full schema contains 10 temporal features and 38 snapshot features (including
group context). Missing external sources remain missing and can prevent full-schema
queries from being usable; the pipeline does not invent feature values.
