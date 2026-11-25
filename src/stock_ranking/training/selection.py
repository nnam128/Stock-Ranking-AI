"""Separate checkpoint-selection experiments, without changing gradient updates."""

from dataclasses import asdict
import math

import pandas as pd
import torch

from stock_ranking.backtesting import run_backtest
from stock_ranking.data.targets import adjusted_open_prices
from stock_ranking.evaluation import ndcg_at_k
from stock_ranking.inference import PredictionPostprocessor
from stock_ranking.models import ModelInputs


class Top5CheckpointSelection:
    """All metrics here are validation diagnostics, never training objectives."""

    def __init__(self, data, raw_prices, portfolio_config):
        if portfolio_config.top_k != 5:
            raise ValueError("This selection experiment requires Top-5")
        self.data, self.config = data, portfolio_config
        partition = next(part for part in data.config.splits if part.name == "validation")
        dates = data.datasets["validation"].dates
        dates = dates[(dates >= pd.Timestamp(partition.start)) & (dates <= pd.Timestamp(partition.end))]
        rows = raw_prices.loc[raw_prices.date_id.isin(dates) & raw_prices.ticker_id.isin(data.config.tickers)]
        self.prices = adjusted_open_prices(rows, dates, data.config.tickers)
        dataset = data.datasets["validation"]
        self.labels = {}
        for position in dataset.positions:
            mask = dataset.return_mask[position] & dataset.input_mask[position]
            values = pd.Series(dataset.returns[position][mask], index=[t for t, keep in zip(dataset.tickers, mask) if keep])
            self.labels[dataset.dates[position].date().isoformat()] = (values.rank(method="dense")-1).to_dict()
        self.processor = PredictionPostprocessor(data.target_transforms, data.inference_config, ranking_mode="return")

    @torch.inference_mode()
    def evaluate(self, model):
        model.eval()
        parameter = next(model.parameters())
        rankings, scores = {}, []
        for batch in self.data.prediction_source("validation").iter_batches():
            inputs = ModelInputs(batch.inputs.temporal.to(parameter.device), batch.inputs.snapshot.to(parameter.device),
                                 batch.inputs.valid_mask.to(parameter.device))
            for query in self.processor.process(model(inputs), batch.metadata):
                order = [item.ticker for item in query.items]
                rankings[query.signal_date] = order
                if query.signal_date in self.labels and query.status == "ok":
                    value = ndcg_at_k(order, self.labels[query.signal_date], 5)
                    if value is not None:
                        scores.append(value)
        portfolio = run_backtest(self.prices, rankings, self.config)
        return {"return_ndcg5": math.fsum(scores)/len(scores),
                "portfolio_return": portfolio.metrics["total_return"],
                "portfolio_sharpe": portfolio.metrics["annualized_sharpe"],
                "portfolio_drawdown": portfolio.metrics["max_drawdown"],
                "return_label_queries": len(scores), "input_only_queries": len(rankings),
                "portfolio_config": asdict(self.config)}
