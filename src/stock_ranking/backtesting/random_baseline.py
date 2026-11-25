"""Batched Monte Carlo for the fully invested, non-overlapping rank portfolio.

This restricted simulator is checked against run_backtest by the experiment.
It requires complete prices, H=R, no rank buffer and terminal liquidation.
"""

import math

import numpy as np

from .allocation import allocation_weights


def random_orders(paths, rebalances, stocks, seed, period):
    """Independent uniform ticker permutations, reproducible by trial identifier.

    A trial's stream is unaffected by the number of other trials. Reusing period
    across phase offsets pairs the sequence of random choices across offsets.
    """
    orders = np.empty((paths, rebalances, stocks), dtype=np.int16)
    template = np.broadcast_to(np.arange(stocks), (rebalances, stocks))
    for trial in range(paths):
        rng = np.random.default_rng(np.random.SeedSequence([seed, period, trial]))
        orders[trial] = rng.permuted(template, axis=1)
    return orders


def simulate_rank_paths(prices, orders, config, anchor=0):
    """Return net NAV and cost summaries for each ordered Top-K selection path."""
    if (config.holding_period != config.rebalance_every or config.rank_buffer is not None
            or config.weighting != "rank" or config.terminal_policy != "liquidate"):
        raise ValueError("Batched baseline requires H=R, rank weights, no buffer, liquidation")
    dates = prices.index
    values = prices.to_numpy(dtype=float)
    if (len(dates) < 3 or not dates.is_monotonic_increasing or dates.has_duplicates
            or dates.tz is not None or not dates.equals(dates.normalize())
            or prices.columns.has_duplicates or not np.isfinite(values).all()
            or (values <= 0).any() or not 0 <= anchor < len(dates)-2):
        raise ValueError("Baseline needs complete positive prices and ordered session dates")
    entries = np.arange(anchor+1, len(dates)-1, config.rebalance_every)
    paths, slots, stocks = orders.shape
    if stocks != len(prices.columns) or slots < len(entries) or paths < 1:
        raise ValueError("Permutation shape does not cover the execution schedule")
    if not np.array_equal(np.sort(orders, axis=2), np.broadcast_to(np.arange(stocks), orders.shape)):
        raise ValueError("Each signal must be a full ticker permutation")
    if config.top_k > stocks:
        raise ValueError("Top-K exceeds the price universe")
    weights, _, _ = allocation_weights(prices.iloc[:1], tuple(prices.columns[:config.top_k]), config)
    rank_weights = np.array(list(weights.values()))
    shares = np.zeros((paths, stocks))
    cash = np.full(paths, config.initial_cash)
    nav = np.empty((paths, len(dates)))
    commissions, slippages, turnover, exposure = (np.zeros(paths) for _ in range(4))
    filled = np.zeros(paths, dtype=np.int64)
    c, s = config.commission_bps/10000, config.slippage_bps/10000
    schedule = {int(position): slot for slot, position in enumerate(entries)}
    rows = np.arange(paths)[:, None]
    for i, mid in enumerate(values):
        old = shares*mid
        before = cash+old.sum(axis=1)
        if i in schedule or i == len(dates)-1:
            if i == len(dates)-1:
                desired = np.zeros_like(old)
            else:
                weights = np.zeros_like(old)
                weights[rows, orders[:, schedule[i], :config.top_k]] = rank_weights
                dust = np.maximum(1., before)[:, None]*1e-12

                def targets(budget):
                    wanted = budget[:, None]*weights
                    return np.where(np.abs(wanted-old) <= dust, old, wanted)

                def spending(wanted):
                    delta = wanted-old
                    cost = ((c+s)*np.abs(delta)+c*s*delta).sum(axis=1)
                    return wanted.sum(axis=1)+cost

                desired = targets(before)
                needs_budget = spending(desired) > before
                low, high = np.zeros(paths), before.copy()
                for _ in range(60):
                    middle = (low+high)/2
                    affordable = spending(targets(middle)) <= before
                    low = np.where(affordable, middle, low)
                    high = np.where(affordable, high, middle)
                desired = np.where(needs_budget[:, None], targets(low), desired)
            delta = desired-old
            traded = np.abs(delta)
            commission = c*(traded+s*delta).sum(axis=1)
            slippage = s*traded.sum(axis=1)
            cash = cash-delta.sum(axis=1)-commission-slippage
            shares = desired/mid
            commissions += commission
            slippages += slippage
            turnover += traded.sum(axis=1)/before
            filled += np.count_nonzero(delta, axis=1)
            if (cash < -np.maximum(1., before)*1e-9).any():
                raise ArithmeticError("Random baseline became leveraged")
            cash = np.maximum(cash, 0.)
        market = (shares*mid).sum(axis=1)
        nav[:, i] = cash+market
        exposure += market/nav[:, i]
    if not np.isfinite(nav).all() or (nav <= 0).any():
        raise ArithmeticError("Random NAV became nonfinite or nonpositive")
    return {"nav": nav, "total_commission": commissions, "total_slippage": slippages,
            "total_cost": commissions+slippages, "total_two_sided_turnover": turnover,
            "filled_orders": filled, "average_exposure": exposure/len(dates)}


def path_metrics(result, config):
    nav = result["nav"]
    returns = nav[:, 1:]/nav[:, :-1]-1
    std = returns.std(axis=1, ddof=1)
    rf = math.expm1(math.log1p(config.annual_risk_free_rate)/config.sessions_per_year)
    return {"ending_nav": nav[:, -1], "total_return": nav[:, -1]/config.initial_cash-1,
            "cagr": (nav[:, -1]/config.initial_cash)**(config.sessions_per_year/returns.shape[1])-1,
            "annualized_sharpe": np.divide((returns.mean(axis=1)-rf)*np.sqrt(config.sessions_per_year),
                                           std, out=np.full_like(std, np.nan), where=std > 0),
            "annualized_volatility": std*np.sqrt(config.sessions_per_year),
            "max_drawdown": (1-nav/np.maximum.accumulate(nav, axis=1)).max(axis=1),
            **{key: value for key, value in result.items() if key != "nav"}}
