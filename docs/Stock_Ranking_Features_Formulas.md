# Stock Ranking Feature Catalog

This document describes the features available to the stock-ranking model: their
meaning, formulas, required data, and input branch. It retains exactly **48
Feature IDs** from the project catalog. Feature tables store columns by ID;
`FEATURE_NAMES` in [features/contracts.py](../src/stock_ranking/features/contracts.py)
provides the corresponding readable names.

The formulas below describe the current implementation defaults. Choices that
were previously open, such as smoothing methods and horizons, remain configurable
research assumptions rather than permanently fixed experimental decisions.
For APIs, external-table schemas, and artifact handling, see
[Feature preparation](FEATURE_PIPELINE.md).

## 1. Model input groups

| Group | IDs | Count | Role |
|---|---|---:|---|
| Temporal | T01-T10 | 10 | Per-stock historical sequences for the GRU |
| Cross-sectional | C01-C10 | 10 | Current stock attributes for the Transformer |
| Group context | G01-G02 | 2 | Current query conditions, broadcast to every stock |
| Additional candidates | The 26 U IDs below | 26 | Additional stock attributes and query context in the snapshot branch |

The full schema has **10 temporal features and 38 snapshot features**. With a
60-session lookback, model inputs have shapes `[B, N, 60, 10]` and `[B, N, 38]`,
plus a boolean `[B, N]` validity mask. `B` is the number of queries and `N` the
number of stock positions. Both branches use the same ticker order.

Implementing all 48 features does not mean that all current observations can use
the full schema. Features remain missing when their inputs or historical windows
are unavailable. Feature selection for an experiment must be explicit.

## 2. Notation and conventions

Subscripts identify stock `i` and trading session `t`; they are omitted from
individual formulas when the meaning is clear.

| Symbol | Meaning |
|---|---|
| `O`, `H`, `L`, `P` | Raw Open, High, Low, and Close |
| `A` | Adjusted closing price, following the data provider's adjustment policy |
| `V` | Trading volume |
| `S` | Positive shares outstanding recorded for the same date |
| `DV` | Estimated traded value: `P * V` |
| `r(k)` | k-session log return: `ln(A_t / A_(t-k))`; `r = r(1)` |
| `MA_w(X)` | Arithmetic mean over the last w sessions, including t |
| `std_w(X)` | Standard deviation over the last w sessions; default `ddof=0` |
| `Q(m,t)` | Eligible stocks in the same market and signal date |
| `median_Q(X)`, `mean_Q(X)` | Median or mean of available values within Q |
| `Rel(X)` | Stock value minus its query median: `X - median_Q(X)` |
| `Z_train(X)` | `(X - mean_train) / (std_train + epsilon)` |
| `r_market(k)`, `r_sector(k)` | k-session log return of an aligned market or sector benchmark |

- Signals use information available **after the close of session t**. No future
  target or later release enters a feature.
- Windows count trading sessions, not calendar days. Missing sessions remain
  explicit; the time series is not compressed around missing records.
- Rolling means, standard deviations, and indicators require complete windows.
- Cross-sectional calculations never combine US and VN. Statistics use valid
  feature values from the eligible stocks in each market/date query.
- Training statistics are fitted per market by default and frozen for validation
  and test data. Standardization is not fitted on the entire dataset.
- Nonfinite results and effectively zero denominators produce missing values.
  The default numerical tolerance is `epsilon=1e-8`.

Price formulas below use raw OHLC by default. The optional consistently adjusted
technical-price basis applies `A / P` to OHLC for cross-session technical
indicators. Returns still use A, while traded value and market capitalization
retain raw Close. Raw price windows crossing stock splits require particular
care; changing the basis is an explicit experimental choice.

## 3. Temporal features: T01-T10

These features describe each stock's own recent behavior. Their historical
sequences form the temporal input branch.

| ID | Name | Meaning | Formula |
|---|---|---|---|
| T01 | `ret_1` | One-session price performance | `ln(A_t / A_(t-1))` |
| T02 | `ret_5` | Short-term momentum over five sessions | `ln(A_t / A_(t-5))` |
| T03 | `ret_20` | Momentum over twenty sessions | `ln(A_t / A_(t-20))` |
| T04 | `vol_20` | Recent variability of daily returns | `std_20(r)` |
| T05 | `log_dv` | Logarithmic scale of estimated trading activity | `ln(1 + P * V)` |
| T06 | `volume_ratio_20` | Current volume relative to its recent average | `V / MA_20(V)` |
| T07 | `distance_ma_20` | Relative distance of Close from its twenty-session mean | `P / MA_20(P) - 1` |
| T08 | `intraday_range` | Intraday high-low range relative to Close | `(H - L) / P` |
| T09 | `candle_body` | Signed price movement from Open to Close | `(P - O) / O` |
| T10 | `drawdown_20` | Largest peak-to-later-trough loss inside the twenty-session window | `max(1 - P_v / P_u)` for `t-19 <= u <= v <= t`, bounded below by zero |

T10 measures **maximum drawdown within the window**, not just the current
distance below the rolling maximum. A stock can recover by t and still have a
positive T10 because it experienced an earlier drawdown within that window.

`P * V` is an OHLCV-based estimate of traded value, not an exact measure based on
trade-level prices or VWAP.

## 4. Cross-sectional features: C01-C10

These features describe each stock at the current signal date. Some preserve
its absolute behavior after train-only scaling; others compare it with its peers
or a market benchmark.

| ID | Name | Meaning | Formula |
|---|---|---|---|
| C01 | `ret_1_scaled` | One-session return on the training-set scale | `Z_train(T01)` |
| C02 | `ret_5_scaled` | Five-session momentum on the training-set scale | `Z_train(T02)` |
| C03 | `ret_20_scaled` | Twenty-session momentum on the training-set scale | `Z_train(T03)` |
| C04 | `ret_5_vs_median` | Five-session momentum above or below the peer median | `Rel(T02)` |
| C05 | `vol_20_scaled` | Volatility on the training-set scale | `Z_train(T04)` |
| C06 | `vol_20_vs_median` | Volatility above or below the peer median | `Rel(T04)` |
| C07 | `log_dv_vs_median` | Log trading activity relative to peers | `Rel(T05)` |
| C08 | `volume_ratio_vs_median` | Unusual volume relative to peers | `Rel(T06)` |
| C09 | `distance_ma_vs_median` | Price-to-average positioning relative to peers | `Rel(T07)` |
| C10 | `ret_5_vs_market` | Five-session performance relative to a market benchmark | `T02 - r_market(5)` |

Only C01, C02, C03, and C05 use the train-fitted feature scaler. C10 needs an
external market benchmark; the stock-universe mean is not substituted for it.

## 5. Group context: G01-G02

| ID | Name | Meaning | Formula |
|---|---|---|---|
| G01 | `return_dispersion` | How widely one-session returns differ across stocks | `std_Q(T01)` with the configured ddof |
| G02 | `positive_breadth` | Share of stocks with positive one-session returns | `count(T01 > 0) / count(valid T01)` |

Both values are identical for every stock in a query. They describe the query's
environment rather than directly ordering its stocks. Missing returns do not
count as zero or negative returns.

## 6. Additional snapshot features: U IDs

The following 26 IDs are available to the snapshot branch. A feature may use a
historical rolling calculation and still be a snapshot feature: the model
receives its current value at t rather than its full historical sequence.

### 6.1. Momentum, technical indicators, and price position

| ID | Name | Meaning | Formula and default |
|---|---|---|---|
| U02 | `momentum_5_relative` | Five-session momentum relative to peers | `Rel(T02)`; identical to C04 |
| U03 | `momentum_20_relative` | Twenty-session momentum relative to peers | `Rel(T03)` |
| U26 | `ma_ratio_relative` | Short-term price trend relative to the longer mean and to peers | `Rel(MA_5(P) / MA_20(P) - 1)` |
| U27 | `price_slope_relative` | Volatility-normalized log-price trend relative to peers | `Rel(b / (T04 + epsilon))`, where b is the OLS slope of the last 20 log prices |
| U28 | `rsi_relative` | Relative strength index above or below the peer median | `Rel(RSI_14(P))`; SMA smoothing by default |
| U30 | `bollinger_position_relative` | Position within Bollinger bands relative to peers | `Rel((P - lower) / (upper - lower))`, with `upper/lower = MA_20(P) +/- 2 * std_20(P)` |
| U31 | `price_range_position_relative` | Position within the recent high-low range relative to peers | `Rel((P - min_20(L)) / (max_20(H) - min_20(L)))` |

For U27, regress `ln(P_(t-W+1+k))` on `k=0,...,W-1`, with an intercept and default
`W=20`. The independent variable is the session number, not elapsed calendar time.

For U28, `gain = max(P_t - P_(t-1), 0)` and
`loss = max(P_(t-1) - P_t, 0)`. RSI is
`100 - 100 / (1 + average_gain / average_loss)`. Fourteen-session SMA or Wilder
smoothing can be selected. Rising-only windows give RSI=100, falling-only windows
give RSI=0, and fully flat windows give RSI=50. Wilder smoothing starts with an
SMA and restarts its warm-up after a missing observation.

Zero-width Bollinger bands or high-low ranges produce missing U30/U31 values.

### 6.2. Volatility and downside risk

| ID | Name | Meaning | Formula and default |
|---|---|---|---|
| U11 | `downside_volatility_relative` | Magnitude of negative returns relative to peers | `Rel(sqrt(mean_20(min(r, 0)^2)))` |
| U12 | `drawdown_relative` | Maximum drawdown above or below the peer median | `Rel(T10)` |
| U13 | `normalized_atr_relative` | Normalized true-range volatility relative to peers | `Rel(ATR_14 / P)`; SMA14 true range by default |
| U15 | `volatility_regime_relative` | Short-term versus longer-term volatility relative to peers | `Rel(std_5(r) / std_20(r) - 1)` |

For U13, `TR_t = max(H_t - L_t, abs(H_t - P_(t-1)), abs(L_t - P_(t-1)))`.
ATR supports SMA or Wilder smoothing. High, Low, and previous Close must use a
consistent price basis. U11 is the root mean square of negative return components,
not the standard deviation of a sample containing only negative returns.

### 6.3. Volume and liquidity

| ID | Name | Meaning | Formula and default |
|---|---|---|---|
| U18 | `traded_value_share` | Stock's share of estimated traded value in its query | `DV / sum_Q(DV)` |
| U20 | `volume_trend_relative` | Short-term versus longer-term volume relative to peers | `Rel(MA_5(V) / MA_20(V) - 1)` |
| U21 | `traded_value_trend_relative` | Short-term versus longer-term traded activity relative to peers | `Rel(MA_5(DV) / MA_20(DV) - 1)` |
| U24 | `zero_return_frequency_relative` | Frequency of unchanged prices relative to peers | `Rel(mean_20(indicator(abs(r) <= delta)))`; default `delta=1e-12` |

U18 depends on the defined query universe. U24 requires complete returns and
positive volume: missing records, missing returns, and zero-volume observations
are not counted as genuine zero-return observations.

### 6.4. Market and sector performance

| ID | Name | Meaning | Formula and default |
|---|---|---|---|
| U06 | `market_excess_return` | Stock performance beyond its market benchmark | `r(h) - r_market(h)`; default h=5 |
| U07 | `sector_excess_return` | Stock performance beyond its sector benchmark | `r(h) - r_sector(h)`; default h=5 |
| U38 | `residual_momentum` | Recent return unexplained by a previously estimated market relationship | `sum(r_u - alpha_hat - beta_hat * r_market_u)` over the last h sessions; default h=20 |

For U38, estimate `r_u = alpha + beta * r_market_u + error_u` with an intercept
over 60 complete paired observations ending at `t-h`. Hold these coefficients
fixed while calculating residuals over `t-h+1,...,t`. The estimation window does
not overlap the residual-aggregation window. An effectively constant market
series or incomplete required window produces a missing value.

U07 requires both sector benchmark history and historical membership known by
the signal date. Today's sector assignment is not automatically applied to the past.

### 6.5. Additional group context

| ID | Name | Meaning | Formula and default |
|---|---|---|---|
| U41 | `group_mean_return` | Average current one-session return in the query | `mean_Q(T01)` |
| U42 | `group_median_momentum` | Typical recent momentum in the query | `median_Q(r(h))`; h=5 by default, configurable to 20 |
| U44 | `return_iqr` | Dispersion of the central half of query returns | `quantile_0.75(T01) - quantile_0.25(T01)` within Q |
| U46 | `trend_breadth` | Share of stocks trading above their twenty-session mean | `count(P > MA_20(P)) / count(valid comparisons)` within Q |
| U47 | `group_median_volatility` | Typical twenty-session volatility in the query | `median_Q(T04)` |

Like G01/G02, these features are broadcast unchanged to every stock in a query.
They can supply context for the model's interpretation of stock-level attributes.

### 6.6. Company size and fundamentals

| ID | Name | Meaning | Formula and default |
|---|---|---|---|
| U57 | `market_cap_relative` | Company size relative to peers on a logarithmic scale | `Rel(ln(P * S))` |
| U59 | `earnings_yield_relative` | Earnings per unit of stock price relative to peers | `Rel(EPS_TTM / P)` |
| U60 | `roe_relative` | Return on equity relative to peers | `Rel(NI_TTM / ((Equity_current + Equity_previous) / 2))` |

U57 uses raw Close and shares with compatible units and corporate-action
adjustments. Adjusted Close is not substituted for raw Close. The merged CSVs retain exact-date raw shares; notebook cleaning resolves shares-only
conflicts by source row order. For US features, filing-dated SEC share counts take
precedence and carry forward only after their availability date. The cleaned raw
choice is retained separately. SEC shares are aligned to the split basis of stored
Close; the latest published count is not claimed to be an observed daily count.

U59/U60 require financial reports available by the signal cutoff. The implemented
defaults use supplied trailing-twelve-month EPS and net income. Negative earnings
are retained; U60 requires both supplied equity values to be positive. Values
are missing when the required financial record or a valid denominator is absent.
The US source builder reconstructs diluted EPS TTM using FY + current YTD minus
prior comparable YTD, with per-share split alignment; this is a valuation
approximation rather than an exact GAAP EPS identity when weighted shares change.
Equity_previous is the comparable prior-year equity. A financial snapshot first
becomes usable on the trading session after its SEC filing date. Dividends,
stock splits, volume, and shares outstanding cannot replace EPS or ROE.

## 7. Data requirements and availability

The merged input files contain:

```csv
Date,Open,High,Low,Close,Adj Close,Volume,Dividends,Stock Splits,share_outstanding
```

The notebook normalizes these to lower-case field names and adds market/ticker
identifiers. `Dividends` and `Stock Splits` support source-data diagnostics; they
are not additional Feature IDs in this catalog.

| Required inputs | Feature IDs | Count |
|---|---|---:|
| Per-stock OHLCV history | T01-T10 | 10 |
| OHLCV and frozen training statistics | C01, C02, C03, C05 | 4 |
| OHLCV across stocks in a market/date query | C04, C06-C09, G01-G02, and the U IDs not listed in the following rows | 27 |
| OHLCV and historical shares outstanding | U57 | 1 |
| Market benchmark history | C10, U06, U38 | 3 |
| Sector benchmark and historical sector membership | U07 | 1 |
| Point-in-time financial statements | U59, U60 | 2 |
| **Total** | **All documented IDs** | **48** |

Current price/shares files can support **42 IDs**, subject to warm-up and missing
data. The six benchmark/sector/financial IDs need external sources. Formula
availability is different from complete row coverage or model readiness; use the
exported feature and query coverage reports for the actual dataset.

## 8. Selection and interpretation notes

- **Duplicate definitions:** C04 equals U02. C10 equals U06 when both use the same
  benchmark and a five-session horizon. All IDs remain in the catalog; an
  experiment may explicitly omit a duplicate from its tensor schema.
- **Context versus stock ranking:** G01/G02 and U41/U42/U44/U46/U47 do not vary
  between stocks in one query. They describe the shared environment.
- **Warm-up:** features with lagged or rolling inputs need sufficient historical
  sessions. A 60-session sequence of fully valid temporal features typically
  needs at least 80 underlying price sessions; missing values can extend this.
- **Missing data:** no future values, arbitrary zeros, or compressed histories
  are used to manufacture feature availability. An unavailable selected feature
  can exclude a ticker from a model query.
- **Research configuration:** population/sample standard deviation, RSI/ATR
  smoothing, technical-price basis, momentum horizons, and regression windows
  must be recorded with each experiment. Current defaults are defined in
  `FeatureConfig` and exported in the feature manifest.
