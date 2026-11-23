"""Next-open, non-overlapping, equal-weight US portfolio simulation."""

import math

import numpy as np
import pandas as pd

from stock_ranking.evaluation.portfolio import portfolio_metrics

from .contracts import BacktestConfig, BacktestResult, session_calendar, session_date
from .signals import prepare_signals


_TRADE_COLUMNS = ["date_id", "signal_date", "ticker_id", "side", "quantity",
                  "reference_price", "execution_price", "reference_notional", "notional",
                  "commission", "slippage_cost", "cash_after", "reason"]
_POSITION_COLUMNS = ["date_id", "ticker_id", "quantity", "mark_price", "market_value", "weight", "stale"]
_EVENT_COLUMNS = ["date_id", "signal_date", "kind", "ticker_id", "detail"]


def _price_tables(prices, calendar):
    required = {"market", "date_id", "ticker_id", "adj_close"}
    if not isinstance(prices, pd.DataFrame) or required - set(prices.columns):
        raise ValueError("prices require market, date_id, ticker_id and adj_close")
    frame = prices.copy()
    if frame.empty or set(frame.market) != {"US"}:
        raise ValueError("prices must contain only US observations")
    if frame.ticker_id.map(lambda x: not isinstance(x, str) or not x.strip()).any():
        raise ValueError("price ticker IDs must be nonempty strings")
    frame["date_id"] = frame.date_id.map(session_date)
    if not frame.date_id.isin(calendar).all():
        raise ValueError("price dates must belong to the supplied US calendar")
    if frame.duplicated(["date_id", "ticker_id"]).any():
        raise ValueError("prices must be unique per US date/ticker")
    frame["adj_close"] = pd.to_numeric(frame.adj_close, errors="raise").astype(float)
    if "adj_open" not in frame:
        if {"open", "close"} - set(frame.columns):
            raise ValueError("supply adj_open, or raw open and close to derive adjusted open")
        raw_close = pd.to_numeric(frame.close, errors="raise").astype(float)
        raw_open = pd.to_numeric(frame.open, errors="raise").astype(float)
        frame["adj_open"] = raw_open * frame.adj_close / raw_close.where(raw_close > 0)
    else:
        frame["adj_open"] = pd.to_numeric(frame.adj_open, errors="raise").astype(float)
    for column in ("adj_open", "adj_close"):
        frame[column] = frame[column].where(np.isfinite(frame[column]) & frame[column].gt(0))
    return tuple(frame.pivot(index="date_id", columns="ticker_id", values=column).reindex(calendar)
                 for column in ("adj_open", "adj_close"))


class _Account:
    def __init__(self, config):
        self.config = config
        self.cash = float(config.initial_cash)
        self.holdings = {}
        self.marks = {}
        self.pending_exits = set()
        self.trades = []
        self.events = []

    def event(self, date, signal, kind, ticker=None, detail=""):
        self.events.append(dict(zip(_EVENT_COLUMNS, (date, signal, kind, ticker, detail))))

    def execute(self, ticker, delta, price, date, signal, reason):
        buy = delta > 0
        execution = price * (1 + self.config.slippage_rate * (1 if buy else -1))
        notional = abs(delta) * execution
        commission = notional * self.config.commission_rate
        cash = self.cash - delta * execution - commission
        if not math.isfinite(cash) or cash < -1e-8 * max(1, self.config.initial_cash):
            raise ArithmeticError("order would create invalid or negative cash")
        quantity = self.holdings.get(ticker, 0.0) + delta
        if quantity < 0:
            raise ArithmeticError("order would create a short position")
        self.cash = max(0.0, cash)  # Roundoff only; material overspending raises above.
        if quantity > 0:
            self.holdings[ticker] = quantity
            self.marks[ticker] = price
        else:
            self.holdings.pop(ticker, None)
            self.marks.pop(ticker, None)
            self.pending_exits.discard(ticker)
        self.trades.append(dict(zip(_TRADE_COLUMNS, (
            date, signal, ticker, "buy" if buy else "sell", abs(delta), price, execution,
            abs(delta) * price, notional, commission, abs(delta) * price * self.config.slippage_rate,
            self.cash, reason,
        ))))

    def rebalance(self, targets, opening, date, signal, reason):
        """Solve a fee-aware target value; fractional shares, sells before buys.

        Untradeable holdings reserve capital. The remaining budget is divided
        over the original target slots: an unavailable new buy leaves its slot
        in cash, without substituting another stock based on execution prices.
        """
        selected = set(targets)
        tradeable = {ticker for ticker in selected | self.holdings.keys()
                     if pd.notna(opening.get(ticker, np.nan))}
        current = {ticker: self.holdings.get(ticker, 0.0) * float(opening[ticker]) for ticker in tradeable}
        budget = self.cash + math.fsum(current.values())
        executable_targets = selected & tradeable
        fee, slip = self.config.commission_rate, self.config.slippage_rate
        buy_cost, sell_cost = slip + fee * (1 + slip), slip + fee * (1 - slip)

        def cost(target_value):
            differences = ((target_value if ticker in executable_targets else 0) - value
                           for ticker, value in current.items())
            return math.fsum(delta * buy_cost if delta >= 0 else -delta * sell_cost for delta in differences)

        target_value = 0.0
        if targets:
            low, high = 0.0, budget / len(targets)
            for _ in range(64):
                middle = (low + high) / 2
                if len(targets) * middle + cost(middle) <= budget:
                    low = middle
                else:
                    high = middle
            target_value = low
        orders = []
        for ticker in sorted(tradeable):
            desired = target_value / opening[ticker] if ticker in executable_targets else 0.0
            delta = desired - self.holdings.get(ticker, 0.0)
            if delta != 0 and (desired == 0 or abs(delta) * opening[ticker] > 1e-11 * max(1, budget)):
                orders.append((ticker, delta, float(opening[ticker])))
        for ticker, delta, price in sorted(orders, key=lambda order: (order[1] > 0, order[0])):
            self.execute(ticker, delta, price, date, signal, reason)
        self.pending_exits = set(self.holdings) - selected
        for ticker in sorted(self.pending_exits):
            self.event(date, signal, "unfilled_sell", ticker, "No valid adjusted open; retain position and retry later opens")
        for ticker in sorted(selected - tradeable):
            kind = "unfilled_rebalance" if ticker in self.holdings else "unfilled_buy"
            self.event(date, signal, kind, ticker, "No valid adjusted open; no replacement ticker")


class BacktestEngine:
    """Consume out-of-sample QueryRanking objects or rankings_to_frame() output.

    Caller supplies the authoritative US session calendar, including historical
    signal/lookback dates. No model is fitted or selected here. A single book
    is rebalanced every horizon_sessions; incomplete final cycles are not opened.
    """

    def __init__(self, config: BacktestConfig | None = None):
        self.config = config or BacktestConfig()

    def run(self, rankings, prices: pd.DataFrame, sessions, *, strategy="ranking") -> BacktestResult:
        if strategy not in {"ranking", "momentum", "equal_weight"}:
            raise ValueError("strategy must be ranking, momentum or equal_weight")
        config = self.config
        calendar = session_calendar(sessions)
        signals = prepare_signals(rankings, config, calendar)
        opens, closes = _price_tables(prices, calendar)
        first = int(calendar.searchsorted(session_date(config.start_date)))
        last = int(calendar.searchsorted(session_date(config.end_date), side="right")) - 1
        if first == 0:
            raise ValueError("calendar must include the signal session before the evaluation period")
        if last - first < config.horizon_sessions:
            raise ValueError("evaluation period needs at least one complete open-to-open holding cycle")
        entries = set(range(first, last - config.horizon_sessions + 1, config.horizon_sessions))
        if not any(calendar[index - 1] in signals for index in entries):
            raise ValueError("no rankings exist for the scheduled signal dates")
        terminal = max(entries) + config.horizon_sessions
        account = _Account(config)
        daily, positions = [], []
        previous_nav = float(config.initial_cash)
        for index in range(first, last + 1):
            date, signal = calendar[index], calendar[index - 1]
            opening, closing = opens.loc[date], closes.loc[date]
            for ticker in account.holdings:
                if pd.notna(opening.get(ticker, np.nan)):
                    account.marks[ticker] = float(opening[ticker])
            nav_open = account.cash + math.fsum(quantity * account.marks[ticker]
                                               for ticker, quantity in account.holdings.items())
            trade_start = len(account.trades)
            if index in entries:
                ordered, status = signals.get(signal, ((), "missing_signal"))
                targets = ()
                if status == "ok":
                    targets = self._select(ordered, strategy, closes, index - 1)
                    account.event(date, signal, "rebalance", detail=",".join(targets))
                else:
                    account.event(date, signal, status, detail="Target cash for this cycle")
                account.rebalance(targets, opening, date, signal, "rebalance")
            elif index == terminal:
                account.event(date, signal, "terminal_liquidation")
                account.rebalance((), opening, date, signal, "terminal_liquidation")
            else:
                for ticker in sorted(account.pending_exits.copy()):
                    if pd.notna(opening.get(ticker, np.nan)):
                        account.execute(ticker, -account.holdings[ticker], float(opening[ticker]),
                                        date, None, "deferred_exit")
                        account.event(date, None, "deferred_exit", ticker)
            stale = 0
            for ticker, quantity in sorted(account.holdings.items()):
                is_stale = pd.isna(closing.get(ticker, np.nan))
                if is_stale:
                    stale += 1
                    account.event(date, None, "stale_valuation", ticker, "Use last known close or today's valid open")
                else:
                    account.marks[ticker] = float(closing[ticker])
            holdings_value = math.fsum(quantity * account.marks[ticker]
                                      for ticker, quantity in account.holdings.items())
            nav = account.cash + holdings_value
            if not math.isfinite(nav) or nav <= 0:
                raise ArithmeticError("portfolio NAV must remain positive and finite")
            for ticker, quantity in sorted(account.holdings.items()):
                value = quantity * account.marks[ticker]
                positions.append(dict(zip(_POSITION_COLUMNS, (
                    date, ticker, quantity, account.marks[ticker], value, value / nav,
                    pd.isna(closing.get(ticker, np.nan)),
                ))))
            today = account.trades[trade_start:]
            daily.append({
                "date_id": date, "cash": account.cash, "holdings_value": holdings_value,
                "nav": nav, "daily_return": nav / previous_nav - 1,
                "commission": math.fsum(trade["commission"] for trade in today),
                "slippage_cost": math.fsum(trade["slippage_cost"] for trade in today),
                "turnover": math.fsum(trade["reference_notional"] for trade in today) / nav_open,
                "stale_positions": stale, "position_count": len(account.holdings),
            })
            previous_nav = nav
        daily = pd.DataFrame(daily)
        trades = pd.DataFrame(account.trades, columns=_TRADE_COLUMNS)
        events = pd.DataFrame(account.events, columns=_EVENT_COLUMNS)
        metrics = portfolio_metrics(daily, config.initial_cash, sessions_per_year=config.sessions_per_year,
                                    risk_free_annual=config.risk_free_annual)
        metrics.update({"trade_count": len(trades), "rebalance_count": int((events.kind == "rebalance").sum()),
                        "unfilled_orders": int(events.kind.str.startswith("unfilled_").sum()),
                        "ending_position_count": len(account.holdings)})
        return BacktestResult(config, strategy, daily, trades,
                              pd.DataFrame(positions, columns=_POSITION_COLUMNS), events, metrics)

    def _select(self, ordered, strategy, closes, signal_index):
        if strategy == "equal_weight":
            return ordered
        if strategy == "ranking":
            return ordered[:self.config.top_k]
        start = signal_index - self.config.momentum_sessions
        if start < 0:
            raise ValueError("momentum baseline needs preceding price history")
        scores = {}
        for ticker in ordered:
            history = closes[ticker].iloc[start:signal_index + 1] if ticker in closes else pd.Series(dtype=float)
            if len(history) != self.config.momentum_sessions + 1 or history.isna().any():
                raise ValueError(f"momentum history incomplete for {ticker}; do not silently change the candidate universe")
            scores[ticker] = math.log(history.iloc[-1] / history.iloc[0])
        return tuple(sorted(ordered, key=lambda ticker: (-scores[ticker], ticker))[:self.config.top_k])


def run_benchmark(rankings, prices, sessions, config: BacktestConfig | None = None):
    """Compare model, momentum and equal-weight universe using the same signals."""
    rankings = rankings.copy() if isinstance(rankings, pd.DataFrame) else tuple(rankings)
    sessions = session_calendar(sessions)
    engine = BacktestEngine(config)
    return {strategy: engine.run(rankings, prices, sessions, strategy=strategy)
            for strategy in ("ranking", "momentum", "equal_weight")}
