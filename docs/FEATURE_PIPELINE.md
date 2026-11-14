# Feature preparation

The feature definitions are documented in the [feature catalog](Stock_Ranking_Features_Formulas_and_Dataset_Mapping.md):
exactly T01–T10, C01–C10, G01–G02 and its 26 U IDs. DataFrame columns use the
IDs; `FEATURE_NAMES` provides their readable names. No additional Feature IDs
are introduced. All 48 are calculated/exported; model feature selection is explicit.
C04/U02 remain duplicate columns, as required by the catalog. C10/U06 coincide
when U06 uses five sessions and the same benchmark.

## Usage

```python
from stock_ranking.features import (
    FeatureConfig, ExternalFeatureData, FeatureScaler, compute_features,
    feature_coverage, make_feature_schema, query_coverage, iter_model_inputs,
)

config = FeatureConfig(lookback=60)
external = ExternalFeatureData()  # Supply the optional tables described below.
base = compute_features(cleaned_data, config=config, external=external,
                        sessions=market_sessions)
scaler = FeatureScaler(config).fit(base, "2018-01-01", "2022-12-31")
features = scaler.transform(base)
schema = make_feature_schema(config.lookback)  # 10 temporal + 38 snapshot.
coverage = feature_coverage(features)
queries = query_coverage(features, schema, sessions=market_sessions)

for batch in iter_model_inputs(features, schema, sessions=market_sessions):
    model_config = batch.model_config()
    batch.validate(model_config)
    # outputs = MultitaskRankingModel(model_config)(batch.inputs)
```

Use a complete cleaned/aligned history when transforming validation/test dates,
then select the desired output dates. Do not transform an isolated split without
its historical context. FeatureScaler fits only C01/C02/C03/C05, with frozen
training-date statistics. A missing market's training statistics causes an error.
`save()`/`load()` persist the feature scaler separately from model checkpoints;
the existing checkpoint currently stores target transforms, not feature scalers.

## Input and missing values

Input is a DataFrame with `market`, `ticker_id`, `date_id`, `open`, `high`, `low`,
`close`, `adj_close`, `volume`, and optional `share_outstanding`, or a dictionary
of cleaned market panels as in EDA. Keys must be unique. Duplicates are rejected;
the feature pipeline does not choose or merge conflicting source rows. Existing
observed/conflict/missing-session flags are respected. `query_eligible`, when
provided, restricts the cross-sectional universe using information known at t.

Provide market-specific session indexes. The pipeline reindexes each ticker
without compressing gaps. Without session indexes it uses the market's input
date union, which cannot detect days missing from every stock. No filling of
prices, shares, benchmark prices or unavailable features is performed.

U57 uses raw Close times positive shares on the exact recorded date, following
the current merge-only CSV policy described in the feature catalog. Shares must have compatible split units and verified historical
availability before using U57 in a historical experiment. The code cannot infer
publication times from these CSVs. Raw merged data files remain unchanged.

For query medians/means, Q is scoped to one market/date, uses observed rows with
consistent positive OHLC and adjusted close and nonnegative volume, and excludes
conflicts and missing sessions. Statistics ignore missing values per feature.
No future target or future survival condition participates in Q.

## Recorded defaults for open choices

| Choice | Default |
|---|---|
| Signal cutoff | After close at t; no future prices or targets in features |
| T04/G01 and train standard deviation | `ddof=0` |
| Scaling | Per market, training interval only; denominator `std + epsilon` |
| MA / Bollinger / range / drawdown | Full 20-session windows; MA5 for short comparisons |
| T10 | Maximum peak-to-subsequent-trough drawdown inside the window, nonnegative |
| U11 | Root mean square of negative parts of 20 returns |
| U13 | SMA14 true range / price; configurable Wilder smoothing |
| U15 | std5 / std20 minus one |
| U24 | 20 complete returns, absolute threshold 1e-12; volume must be positive |
| U27 | OLS log-price slope over 20 sessions / (vol20 + epsilon) |
| U28 | SMA14 RSI, configurable Wilder; flat windows give RSI=50 |
| U30 | MA20 ± 2 std20 |
| U31 | Close position within rolling 20-session low/high |
| U06 / U07 / U42 | Five-session momentum |
| U38 | OLS with intercept over 60 paired returns ending at t−20; residual sum over t−19…t |
| U59 | Supplied EPS TTM; negative EPS retained |
| U60 | Supplied net income TTM / average of supplied current/previous positive equity |
| Technical price basis | Raw OHLC, matching the document; configurable consistently adjusted cross-day OHLC |
| Numerical safety | Nonfinite results / effectively zero denominators become missing |

Raw rolling indicators can have artificial split jumps. Set
`technical_price_basis="adjusted"` only after approving the corresponding source
adjustment policy; factor is Adj Close / Close. DV, intraday ratios and market
capitalization retain their documented raw-price definitions. The transform
cannot establish whether a vendor's adjusted historical series was available
point-in-time. These are implementation defaults, not newly agreed research rules.

## Optional external tables

These are separate, explicit inputs; their absence leaves dependent IDs missing.
Date columns are parsed as local calendar dates, preserving the original day.

| Field on ExternalFeatureData | Required columns | Features |
|---|---|---|
| market_prices | market, date_id, adj_close | C10, U06, U38 |
| sector_prices | market, sector_id, date_id, adj_close | U07 |
| sector_membership | market, ticker_id, available_date, sector_id | U07 |
| financials | market, ticker_id, available_date, eps_ttm, net_income_ttm, equity_current, equity_previous | U59, U60 |

`available_date` must be the first session on which the record can be used at the
signal cutoff, not the financial period-end date. Sector records must describe
membership effective and known by that date. Sector membership and financial
records use a backward availability join per market/ticker; future releases are
never backfilled. Supplied TTM values/period pairing are the caller's responsibility.
Availability keys and benchmark dates must be unique; conflicting releases are
rejected instead of resolved arbitrarily. Benchmarks are aligned to stock sessions
and missing benchmark observations are not filled.

The notebook optionally reads these four CSVs from `data/external/`, using field
names as filenames, e.g. `market_prices.csv`. Their market keys must be US/VN,
matching the cleaned panels. Unknown benchmarks are never replaced by the average
of the stock universe. Missing EPS/ROE are never inferred from dividends.

## Contracts and model tensors

`FeatureSchema` remains in `inference/contracts.py`. The full schema is:
temporal `[B,N,60,10]`, snapshot `[B,N,38]`, and valid_mask `[B,N]`.
ModelInputs retains its three tensor fields. Its optional `lookback=` validation
checks the feature-schema history length without breaking existing model calls.
PreparedQueries carries market/schema/metadata outside those tensors.

Every ticker uses the same deterministic axis in both branches, masks and
metadata. Histories are oldest-first; there is no per-timestep or per-feature
mask. A valid ticker must have finite features for the whole selected history
and snapshot. Missing values remain on excluded positions. Queries below the
minimum stock count are skipped; coverage reports them explicitly. Batches never
mix markets, and validators/training experiments should consume one market at a time.

All 48 formulas being implemented does not imply the current files yield
model-ready queries: six IDs need external data, U57 is sparse, and gaps require
fresh warm-up. The full-schema query count can therefore be zero. To run an
ablation, pass an explicit subset of documented IDs to make_feature_schema;
features are never silently removed. Targets and their task masks remain separate
in MultitaskTargets/TrainingBatch and are not generated by this feature module.
