# Data Contract

## Data Grain

Each record represents one `(date_id, ticker_id)` pair. All records sharing a `date_id` form one ranking query. Ranking loss, NDCG, and Rank IC must be computed within that query.

## Required Columns

| Column | Type | Contract |
|---|---|---|
| `date_id` | date/string | Decision date `t` |
| `ticker_id` | string | Stable stock identifier in the dataset |
| `feature_*` | float | Computed only from information available at or before `t` |
| `future_return` | float | Return from `t` to `t+h` |
| `future_volatility` | positive float | Daily-return volatility from `t+1` to `t+h` |
| `risk_adjusted_quality` | float | `future_return / max(future_volatility, floor)` |
| `relevance_label` | integer in `{0, 1, 2}` | Date-query percentile label |
| `split` | string | `train`, `validation`, or `test` |

## Validation Rules

- `(date_id, ticker_id)` must be unique.
- No feature may use information later than `date_id`.
- Training, validation, and test periods must not overlap in time.
- `relevance_label` must be computed within each date query, not globally.
- Queries with fewer than 20 valid stocks must be flagged or excluded according to configuration.
