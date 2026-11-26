"""Long-only, self-financing Top-K cohorts with next-session-open execution.

Each cohort holds for H sessions. Overlapping schedules reserve 1/ceil(H/R)
of portfolio NAV per cohort. Matured holdings and new targets are netted before
fees; fractional adjusted-price units and deterministic ticker ties are assumed.
"""

from collections import defaultdict
import math
import json

import numpy as np
import pandas as pd

from .contracts import BacktestConfig, BacktestResult
from .metrics import portfolio_metrics
from .allocation import select_tickers, allocation_weights


def run_backtest(prices: pd.DataFrame, rankings: dict, config: BacktestConfig, *, risk_prices=None) -> BacktestResult:
    prices = prices.copy().astype(float)
    dates = pd.DatetimeIndex(prices.index)
    if (len(dates) < 3 or dates.tz is not None or dates.isna().any() or dates.has_duplicates
            or not dates.is_monotonic_increasing or not dates.equals(dates.normalize())):
        raise ValueError("Backtest needs at least three ordered, unique, timezone-naive session dates")
    prices.index = dates
    if prices.columns.has_duplicates or any(not isinstance(t, str) or not t.strip() for t in prices.columns):
        raise ValueError("Price ticker columns must be unique nonempty strings")
    values = prices.to_numpy()
    if np.isinf(values).any() or (np.isfinite(values) & (values <= 0)).any():
        raise ValueError("Prices must be positive finite values or explicit missing NaNs")
    if config.top_k > len(prices.columns):
        raise ValueError("top_k exceeds the price universe")
    if config.rank_buffer is not None and config.rank_buffer > len(prices.columns):
        raise ValueError("rank_buffer exceeds the price universe")
    history_prices = prices if risk_prices is None else risk_prices.copy().astype(float)
    if (not isinstance(history_prices.index, pd.DatetimeIndex) or history_prices.index.has_duplicates
            or history_prices.index.tz is not None or history_prices.index.isna().any()
            or not history_prices.index.is_monotonic_increasing
            or not history_prices.index.equals(history_prices.index.normalize())
            or list(history_prices.columns) != list(prices.columns)):
        raise ValueError("Risk history must use ordered session dates and the same ticker columns")
    history_values = history_prices.to_numpy()
    if np.isinf(history_values).any() or (np.isfinite(history_values) & (history_values <= 0)).any():
        raise ValueError("Risk prices must be positive finite values or missing NaNs")
    if not np.allclose(history_prices.reindex(prices.index).to_numpy(), values, equal_nan=True):
        raise ValueError("Risk history must match execution prices during evaluation")
    signals = {}
    for date, tickers in rankings.items():
        date = pd.Timestamp(date)
        tickers = tuple(tickers)
        if date not in dates or date in signals:
            raise ValueError("Signal dates must be unique sessions inside the backtest")
        if len(set(tickers)) != len(tickers) or set(tickers)-set(prices.columns):
            raise ValueError("Ranking tickers must be unique and belong to the price universe")
        signals[date] = tickers
    if not signals:
        raise ValueError("Backtest requires at least one prediction signal")
    anchor = int(dates.get_indexer([min(signals)])[0])
    sleeves = math.ceil(config.holding_period/config.rebalance_every)
    commission_rate, slippage_rate = config.commission_bps/10_000, config.slippage_bps/10_000
    cash = float(config.initial_cash)
    active, rows, orders, positions, cohorts, events = [], [], [], [], [], []
    cohort_id = 0

    def aggregate(items):
        holdings = defaultdict(float)
        for item in items:
            for ticker, shares in item["shares"].items():
                holdings[ticker] += shares
        return dict(holdings)

    for i, date in enumerate(dates):
        mid = prices.loc[date]
        before = aggregate(active)
        for ticker, shares in before.items():
            if shares and not np.isfinite(mid[ticker]):
                raise ValueError(f"Cannot value/execute held stock with a missing price: {date.date()} {ticker}")
        nav_before = cash+sum(shares*mid[ticker] for ticker, shares in before.items())
        matured = [item for item in active if item["exit_position"] == i]
        active = [item for item in active if item["exit_position"] != i]
        released = aggregate(matured)
        available = max(0., cash+sum(shares*mid[ticker] for ticker, shares in released.items()))
        chosen, signal_date, exit_position, eligible = (), None, None, False
        signal_position = i-1
        scheduled = signal_position >= anchor and (signal_position-anchor) % config.rebalance_every == 0
        if scheduled:
            signal_date = dates[signal_position]
            if i == len(dates)-1:
                events.append({"date": date, "signal_date": signal_date, "reason": "no_holding_session_remaining"})
            elif signal_date not in signals:
                events.append({"date": date, "signal_date": signal_date, "reason": "missing_signal"})
            elif len(signals[signal_date]) < config.top_k:
                events.append({"date": date, "signal_date": signal_date, "reason": "insufficient_candidates"})
            elif config.terminal_policy == "complete_horizon" and i+config.holding_period >= len(dates):
                events.append({"date": date, "signal_date": signal_date, "reason": "incomplete_holding_horizon"})
            else:
                selected = select_tickers(signals[signal_date], released, config.top_k, config.rank_buffer)
                chosen = tuple(ticker for ticker in signals[signal_date] if ticker in selected)
                exit_position = min(i+config.holding_period, len(dates)-1)
                eligible = True
        weights, allocation_policy, observations = {}, "no_entry", 0
        if eligible:
            weights, allocation_policy, observations = allocation_weights(
                history_prices.loc[:signal_date], chosen, config)
            if "fallback" in allocation_policy:
                events.append({"date": date, "signal_date": signal_date, "reason": allocation_policy})
        fillable = tuple(ticker for ticker in chosen if np.isfinite(mid[ticker]))
        for ticker in set(chosen)-set(fillable):
            events.append({"date": date, "signal_date": signal_date, "ticker": ticker,
                           "reason": "unfilled_entry_missing_price"})
        dust = max(1., nav_before)*1e-12

        def targets(budget):
            if not eligible:
                return {}
            desired = {ticker: budget*weights[ticker]/mid[ticker] for ticker in fillable}
            for ticker in set(desired) | set(released):
                if abs((desired.get(ticker, 0.)-released.get(ticker, 0.))*mid[ticker]) <= dust:
                    if ticker in released:
                        desired[ticker] = released[ticker]
                    else:
                        desired.pop(ticker, None)
            return desired

        def execution_cost(desired):
            total = 0.
            for ticker in set(desired) | set(released):
                delta = desired.get(ticker, 0.)-released.get(ticker, 0.)
                notional = abs(delta)*mid[ticker]
                side = 1 if delta > 0 else -1
                total += notional*(slippage_rate+commission_rate*(1+side*slippage_rate))
            return total

        budget = min(nav_before/sleeves, available) if eligible else 0.
        desired = targets(budget)
        if sum(shares*mid[t] for t, shares in desired.items())+execution_cost(desired) > available:
            low, high = 0., budget
            for _ in range(60):
                candidate = (low+high)/2
                target = targets(candidate)
                if sum(shares*mid[t] for t, shares in target.items())+execution_cost(target) <= available:
                    low = candidate
                else:
                    high = candidate
            desired = targets(low)
        day_commission = day_slippage = turnover_notional = 0.
        for ticker in sorted(set(desired) | set(released)):
            delta = desired.get(ticker, 0.)-released.get(ticker, 0.)
            if not delta:
                continue
            side = 1 if delta > 0 else -1
            fill = mid[ticker]*(1+side*slippage_rate)
            notional = abs(delta)*fill
            fee, slip = notional*commission_rate, abs(delta)*mid[ticker]*slippage_rate
            flow = -delta*fill-fee
            cash += flow
            day_commission += fee
            day_slippage += slip
            turnover_notional += abs(delta)*mid[ticker]
            orders.append({"date": date, "signal_date": signal_date, "ticker": ticker,
                           "side": "buy" if delta > 0 else "sell", "shares": abs(delta),
                           "mid_price": mid[ticker], "fill_price": fill, "fill_notional": notional,
                           "commission": fee, "slippage": slip, "cash_flow": flow})
        if desired:
            cohort_id += 1
            active.append({"id": cohort_id, "exit_position": exit_position, "shares": desired})
            cohorts.append({"cohort": cohort_id, "signal_date": signal_date, "entry_date": date,
                            "exit_date": dates[exit_position], "terminal_exit": exit_position < i+config.holding_period,
                            "names": len(desired), "entry_mid_value": sum(mid[t]*s for t, s in desired.items()),
                            "allocation_policy": allocation_policy, "risk_observations": observations,
                            "risk_asof": signal_date, "target_weights": json.dumps(weights, sort_keys=True)})
        holdings = aggregate(active)
        market_value = sum(shares*mid[ticker] for ticker, shares in holdings.items())
        nav = cash+market_value
        if cash < -max(1., nav_before)*1e-9 or nav <= 0 or not math.isfinite(nav):
            raise ArithmeticError("Portfolio became leveraged, insolvent or nonfinite")
        if cash < 0:
            cash = 0.
            nav = market_value
        if abs(nav-(nav_before-day_commission-day_slippage)) > max(1., nav_before)*1e-8:
            raise ArithmeticError("Trade cash flows do not reconcile to portfolio NAV")
        for ticker, shares in sorted(holdings.items()):
            positions.append({"date": date, "ticker": ticker, "shares": shares,
                              "market_value": shares*mid[ticker], "weight": shares*mid[ticker]/nav})
        rows.append({"date": date, "nav": nav, "cash": max(0., cash), "market_value": market_value,
                     "exposure": market_value/nav, "active_cohorts": len(active),
                     "commission": day_commission, "slippage": day_slippage,
                     "turnover": turnover_notional/nav_before})
    daily = pd.DataFrame(rows)
    daily["return"] = daily.nav.pct_change().fillna(0.)
    trades = pd.DataFrame(orders, columns=["date", "signal_date", "ticker", "side", "shares", "mid_price", "fill_price",
                                         "fill_notional", "commission", "slippage", "cash_flow"])
    return BacktestResult(daily, trades,
                          pd.DataFrame(positions, columns=["date", "ticker", "shares", "market_value", "weight"]),
                          pd.DataFrame(cohorts, columns=["cohort", "signal_date", "entry_date", "exit_date", "terminal_exit", "names", "entry_mid_value", "allocation_policy", "risk_observations", "risk_asof", "target_weights"]),
                          pd.DataFrame(events, columns=["date", "signal_date", "ticker", "reason"]),
                          portfolio_metrics(daily, trades, config))
