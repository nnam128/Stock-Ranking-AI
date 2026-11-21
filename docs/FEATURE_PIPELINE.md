# Feature preparation

The feature definitions are documented in the [feature catalog](Stock_Ranking_Features_Formulas.md):
exactly T01–T10, C01–C10, G01–G02 and its 26 U IDs. DataFrame columns use the
IDs; `FEATURE_NAMES` provides their readable names. No additional Feature IDs
are introduced. All 48 are calculated/exported; model feature selection is explicit.
C04/U02 remain duplicate columns, as required by the catalog. C10/U06 coincide
when U06 uses five sessions and the same benchmark.

## Notebook workflow

Run [01_data_preparation.ipynb](../notebooks/eda/01_data_preparation.ipynb) first,
then [02_horizon_selection.ipynb](../notebooks/eda/02_horizon_selection.ipynb),
using the same Python environment. The first notebook invokes the existing
`src/merge_raw_data.py` exact-date merge, reads `data/processed/nasdaq` and
`data/processed/VN30`, and exports feature Parquet files, scaler, manifest and
coverage reports to `data/processed/features/`. The second reads those Parquet
files directly. Both locate the repository from the working directory and its
parents; no manual copy or symlink is needed. See the [run guide](../notebooks/eda/README.md).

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

Notebook cleaning treats duplicates per field: agreeing OHLCV is retained, and
conflicting shares use the last record in the merged CSV's original row order.
`shares_conflict` and `shares_resolution="last_raw_record"` retain provenance;
`duplicate_conflict` is reserved for unresolved OHLCV conflicts. Raw candidates
and the selected record are saved in `data/processed/features/shares_conflict_audit.csv`.
Cleaned panels are saved in `data/interim/{US,VN}_cleaned.parquet`. Source row order
is a reproducible heuristic, not a verified publication or revision order. The cleaned panels keep that raw policy. For US feature calculation, filing-dated
SEC shares take precedence; `share_outstanding_raw` preserves the cleaned raw
selection and `shares_from_sec` identifies the override. Financial shares use a
backward availability join, so only counts published before the signal are carried
forward. No future filing is backfilled. Raw merged CSVs remain unchanged.

U57 uses stored Close times positive shares in compatible split units. SEC share
counts and EPS are aligned to the split basis already embedded in the stored
Yahoo Close series. This is a common-basis valuation convention, not a claim that
the vendor's historical price snapshot is an unrevised point-in-time database.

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

The notebook reads these four CSVs from `data/external/` when supplied, using
field names as filenames, e.g. `market_prices.csv`. If the market-prices file is
absent, `load_market_benchmark_prices` normalizes `data/raw/market/SPY.csv` as
an explicit US benchmark. It preserves local trading dates and uses Adj Close;
duplicate dates or invalid prices raise an error, and no missing sessions are
filled. A supplied market-prices CSV takes precedence over this fallback.

The research universe after EDA is the 20 configured US stocks. SPY supplies
C10/U06 (equal at the default five-session horizon) and U38. U38 needs a complete
60-session regression window ending before its 20-session residual-return window,
so the initial 80 sessions have no U38 value. The same US benchmark is never
assigned to VN; VN remains in the historical preparation/coverage audit.

The normalized input is exported as `data/processed/features/market_benchmark_prices.csv`.
`feature_manifest.json` records the research universe, source paths, source hashes
and the external preparation manifest. Unknown benchmarks are never replaced by
the stock-universe average, and EPS/ROE are never inferred from dividends.

### Preparing US sector and financial inputs

```bash
# Initial public SEC download; sector archive is optional if ETF CSVs are present.
python scripts/prepare_us_external_features.py --download --sector-zip /path/to/market.zip
# Offline rebuild from the cached SEC snapshots and imported ETF CSVs:
python scripts/prepare_us_external_features.py
```

Then Run All in notebook 01 and notebook 02. The builder uses the existing US
cleaned calendar, so notebook 01 must have completed at least once beforehand.
No network download occurs during normal notebook execution.

- `configs/data/us_external_features.json` fixes the 20 ticker/CIK/ETF mappings.
  The sector proxy assignments are anchored to public pre-2020 fund reports;
  they are held constant as a research convention, not claimed to be a licensed
  historical GICS database. TSLA uses an automotive/consumer-discretionary proxy;
  ETF membership itself is not required.
- `data/external/sector_prices.csv` and `sector_membership.csv` enable U07. The
  provided archive is imported into `data/raw/sector_etfs/`, preserving old inputs.
- `data/external/financials.csv` supplies U59/U60 and shares. SEC Company Facts
  snapshots are cached by CIK, and original filing XBRL packages supply Meta's
  class-A plus class-B share totals missing from the entity-level API.
- Every financial update is available on the first trading session strictly
  after its SEC filing date, not its fiscal period-end. Facts subsequently
  restated in later filings do not replace values at earlier signal dates.
- TTM income uses reported TTM where available, otherwise FY + current YTD minus
  comparable prior YTD. Diluted EPS uses its own FY/YTD bridge, aligned per fact
  to the stored Close split basis. EPS addition is a valuation approximation
  because weighted share counts and EPS rounding can vary between periods.
- ROE pairs the latest fiscal-period equity with comparable prior-year equity.
  The existing positive-equity rule remains: SBUX has no U60 in this dataset
  because its book equity is negative. This is a denominator restriction, not
  missing SEC data; it must not be filled with zero or fabricated positive equity.
- SEC shares are the latest published count, not an observed daily count. Their
  date/accession is retained, and class totals are deduplicated before summation.
  Original raw shares choices remain in the feature Parquet for comparison.

Source URLs, source hashes, filing accessions and reconstruction policies are
saved in `external_manifest.json` and copied into the feature manifest.

Current US availability is U07 99.70% (five initial sessions missing), U57/U59
100%, and U60 95% (SBUX excluded by the equity rule). A full-48-feature query still
requires an explicit model missing-data policy or appropriate valid-mask/minimum
stock settings: the unchanged minimum of 20 valid stocks gives zero such queries
because at most 19 stocks have U60.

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
model-ready queries: feature warm-up and the positive-equity restriction for U60
still apply. US sector/fundamental inputs are now connected; VN remains an audit
comparison without those external sources. The full-schema query count can still
be zero at an unchanged minimum of 20 valid stocks. To run an
ablation, pass an explicit subset of documented IDs to make_feature_schema;
features are never silently removed. Targets and their task masks remain separate
in MultitaskTargets/TrainingBatch and are not generated by this feature module.


## US 47-feature training loader

The first training configuration excludes U60 and retains all 20 US tickers.
`stock_ranking.data.load_ranking_data` builds complete-date PyTorch loaders with
10 temporal and 37 snapshot features, 60-session histories and 5-session targets.
It refits input transforms from train (including rebuilding C01/C02/C03/C05 from
raw sources), purges labels crossing each split end, and fits target transforms
and the volatility floor only on retained training labels. It does not overwrite
the full 48-feature Parquet. The existing trainer and final-ranking validator
consume its source adapters directly.

Run `python scripts/prepare_us47_dataset.py --smoke-test`. Artifacts are grouped
under `data/processed/datasets/us_47_h5/`. See [DATA_LOADER.md](DATA_LOADER.md) for
shapes, usage, masks, inference preprocessing and the exact split counts.
