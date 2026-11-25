"""Targets, purging, ticker alignment and frozen preprocessing of real loaders."""

from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest
import torch

from stock_ranking.data import (
    DateSplit, InputTransforms, RankingDataConfig, US_47_FEATURES, dense_relevance,
    forward_targets, prepare_ranking_data,
)


@pytest.fixture
def panels():
    dates = pd.bdate_range("2020-01-02", periods=90)
    records = []
    for i, ticker in enumerate(("C", "A", "B")):
        for t, date in enumerate(dates):
            close = 100 + t*(.1+.01*i) + 2*np.sin(t/3+i)
            open_ = close*(1+.002*np.sin(t+i))
            record = {"market": "US", "ticker_id": ticker, "date_id": date,
                      "open": open_, "high": max(open_, close)+1,
                      "low": min(open_, close)-1, "close": close,
                      "adj_close": close, "volume": 1000.}
            record.update({name: .03*t+i+j+np.sin(t*.19+i)
                           for j, name in enumerate(US_47_FEATURES)})
            # Deliberately unusable precomputed scaling must be ignored/refitted.
            for name in ("C01", "C02", "C03", "C05"):
                record[name] = 1_000_000.
            records.append(record)
    features = pd.DataFrame(records)
    prices = features[["market", "ticker_id", "date_id", "open", "high", "low", "close", "adj_close", "volume"]].copy()
    config = RankingDataConfig(
        tickers=("C", "A", "B"), lookback=3, horizon=2,
        min_input_stocks=3, min_labelled_stocks=3, top_k=1, batch_size=7,
        splits=(DateSplit("train", str(dates[0].date()), str(dates[44].date())),
                DateSplit("validation", str(dates[45].date()), str(dates[64].date())),
                DateSplit("test", str(dates[65].date()), str(dates[-1].date()))),
    )
    return features, prices, dates, config


def test_target_execution_dates_and_missing_intermediate_open():
    dates = pd.bdate_range("2022-01-03", periods=12)
    opens = np.array([100, 101, 103, 102, 108, 111, 115, 119, 116, 123, 127, 129.])
    prices = pd.DataFrame({"date_id": dates, "ticker_id": "A", "open": opens,
                           "close": opens, "adj_close": opens})
    result = forward_targets(prices, dates, ("A",), horizon=3)
    steps = np.diff(np.log(opens[1:5]))
    assert result.loc[0, "entry_date"] == dates[1]
    assert result.loc[0, "label_end_date"] == dates[4]
    assert np.isclose(result.loc[0, "return_log_h"], np.log(opens[4]/opens[1]))
    assert np.isclose(result.loc[0, "volatility_h"], np.std(steps, ddof=1)*np.sqrt(3))
    assert result.label_end_date.tail(4).isna().all()
    prices.loc[3, "open"] = np.nan
    broken = forward_targets(prices, dates, ("A",), horizon=3)
    assert pd.isna(broken.loc[0, "return_log_h"]) and pd.isna(broken.loc[0, "volatility_h"])


def test_dense_relevance_preserves_ties_and_direction():
    scores = pd.DataFrame([[2., 2., -1., np.nan]])
    ranks = dense_relevance(scores, scores.notna())
    np.testing.assert_allclose(ranks, [[1., 1., 0., np.nan]], equal_nan=True)


def test_zero_volatility_has_finite_log_target():
    dates = pd.bdate_range("2022-01-03", periods=10)
    prices = pd.DataFrame({"date_id": dates, "ticker_id": "A", "open": 100.,
                           "close": 100., "adj_close": 100.})
    result = forward_targets(prices, dates, ("A",), horizon=2)
    assert result.loc[0, "volatility_h"] == 0.
    assert np.isclose(result.loc[0, "log_volatility_h"], np.log(1e-8))


def test_default_schema_is_47_features_and_splits_cannot_overlap():
    config = RankingDataConfig()
    assert len(config.feature_ids) == 47 and "U60" not in config.feature_ids
    with pytest.raises(ValueError, match="nonoverlapping"):
        replace(config, splits=(DateSplit("train", "2020-01-01", "2021-01-01"),
                                DateSplit("validation", "2021-01-01", "2022-01-01")))


def test_optional_ohlcv_rank_inputs_preserve_dates_and_fit_no_future_statistics(panels):
    from stock_ranking.features.contracts import OHLCV_INPUT_IDS, RANK_INPUT_IDS
    features, prices, dates, config = panels
    base = prepare_ranking_data(features, prices, dates, config)
    cfg = replace(config, feature_ids=config.feature_ids+OHLCV_INPUT_IDS+RANK_INPUT_IDS)
    extended = prepare_ranking_data(features, prices, dates, cfg)
    for split in base.datasets:
        np.testing.assert_array_equal(base.datasets[split].positions, extended.datasets[split].positions)
    assert extended.target_transforms == base.target_transforms
    for name in base.input_transforms.means:
        assert extended.input_transforms.means[name] == base.input_transforms.means[name]
        assert extended.input_transforms.scales[name] == base.input_transforms.scales[name]
    future = features.copy()
    future.loc[future.date_id >= dates[45], ["open", "high", "low", "close", "volume"]] *= 1000
    changed = prepare_ranking_data(future, prices, dates, cfg)
    assert changed.input_transforms == extended.input_transforms
    assert changed.target_transforms == extended.target_transforms


def test_purge_preserves_context_but_never_crosses_label_boundary(panels):
    features, prices, dates, config = panels
    data = prepare_ranking_data(features, prices, dates, config)
    assert {name: len(ds) for name, ds in data.datasets.items()} == {"train": 40, "validation": 17, "test": 22}
    for split in config.splits:
        selected = data.targets.loc[data.targets.split.eq(split.name) & data.targets.ranking_mask]
        assert selected.label_end_date.le(pd.Timestamp(split.end)).all()
        assert selected.date_id.between(split.start, split.end).all()
    val = data.datasets["validation"][0]
    assert val.metadata.signal_date == dates[45].date().isoformat()
    # The first validation history retains preceding training dates 43 and 44.
    source = data.input_transforms.transform(features).set_index(["date_id", "ticker_id"])
    expected = source.loc[(dates[43], "A"), "T01"]
    assert np.isclose(val.batch.inputs.temporal[0, 0, 0, 0].item(), expected)
    assert data.input_transforms.fit_last_date == dates[41].date().isoformat()


def test_future_features_and_labels_cannot_change_train_artifacts(panels):
    features, prices, dates, config = panels
    first = prepare_ranking_data(features, prices, dates, config)
    changed_features, changed_prices = features.copy(), prices.copy()
    changed_features.loc[changed_features.date_id.ge(dates[45]), list(US_47_FEATURES)] *= 1000
    changed_prices.loc[changed_prices.date_id.ge(dates[45]), ["open", "high", "low", "close", "adj_close"]] *= 100
    second = prepare_ranking_data(changed_features, changed_prices, dates, config)
    assert first.input_transforms == second.input_transforms
    assert first.target_transforms == second.target_transforms
    assert first.inference_config == second.inference_config
    pd.testing.assert_frame_equal(first.targets.loc[first.targets.split.eq("train") & first.targets.supervised_query],
                                  second.targets.loc[second.targets.split.eq("train") & second.targets.supervised_query])


def test_refits_scaled_columns_instead_of_trusting_eda_values(panels):
    features, prices, dates, config = panels
    first = prepare_ranking_data(features, prices, dates, config)
    features[["C01", "C02", "C03", "C05"]] = np.nan
    second = prepare_ranking_data(features, prices, dates, config)
    assert first.input_transforms == second.input_transforms
    torch.testing.assert_close(first.datasets["train"][0].batch.inputs.snapshot,
                               second.datasets["train"][0].batch.inputs.snapshot)


def test_missing_future_label_does_not_remove_input_context_token(panels):
    features, prices, dates, config = panels
    prices.loc[prices.ticker_id.eq("C") & prices.date_id.eq(dates[30]), "open"] = np.nan
    config = replace(config, min_labelled_stocks=2)
    data = prepare_ranking_data(features, prices, dates, config)
    index = data.datasets["train"].signal_dates.get_loc(dates[27])
    sample = data.datasets["train"][index]
    assert sample.batch.inputs.valid_mask.sum().item() == 3
    assert sample.batch.targets.ranking_mask.sum().item() == 2
    assert sample.metadata.tickers == ("A", "B", "C")
    assert not sample.batch.targets.return_mask[0, 2]


def test_known_input_flags_exclude_ticker_even_if_features_are_finite(panels):
    features, prices, dates, config = panels
    features["query_eligible"] = True
    features.loc[features.ticker_id.eq("C") & features.date_id.eq(dates[25]), "query_eligible"] = False
    data = prepare_ranking_data(features, prices, dates,
                                replace(config, min_input_stocks=2, min_labelled_stocks=2))
    for date in dates[25:28]:
        index = data.datasets["train"].signal_dates.get_loc(date)
        sample = data.datasets["train"][index]
        assert sample.batch.inputs.valid_mask.tolist() == [[True, True, False]]


def test_nullable_missing_feature_is_masked_without_compressing_history(panels):
    features, prices, dates, config = panels
    features["T01"] = features.T01.astype("Float64")
    features.loc[features.ticker_id.eq("C") & features.date_id.eq(dates[25]), "T01"] = pd.NA
    data = prepare_ranking_data(features, prices, dates,
                                replace(config, min_input_stocks=2, min_labelled_stocks=2))
    index = data.datasets["train"].signal_dates.get_loc(dates[27])
    assert data.datasets["train"][index].batch.inputs.valid_mask.tolist() == [[True, True, False]]


def test_row_order_and_ticker_alignment_are_deterministic(panels):
    features, prices, dates, config = panels
    first = prepare_ranking_data(features, prices, dates, config)
    second = prepare_ranking_data(features.sample(frac=1, random_state=7),
                                  prices.sample(frac=1, random_state=11), dates, config)
    a, b = first.datasets["train"][2], second.datasets["train"][2]
    assert a.metadata == b.metadata
    torch.testing.assert_close(a.batch.inputs.temporal, b.batch.inputs.temporal)
    torch.testing.assert_close(a.batch.targets.standardized_return, b.batch.targets.standardized_return)


def test_loader_batches_complete_dates_keeps_last_batch_and_repeats_seed(panels):
    data = prepare_ranking_data(*panels)
    batches = list(data.loader("train", epoch=1))
    assert sum(batch.inputs.temporal.shape[0] for batch in batches) == 40
    assert batches[-1].inputs.temporal.shape == (5, 3, 3, 10)
    assert batches[-1].inputs.snapshot.shape == (5, 3, 37)
    one = list(data.loader("train", epoch=1))
    two = list(data.loader("train", epoch=2))
    torch.testing.assert_close(batches[0].targets.standardized_return, one[0].targets.standardized_return)
    assert not torch.equal(one[0].targets.standardized_return, two[0].targets.standardized_return)
    ordered = [m.signal_date for b in data.validation_source().iter_batches() for m in b.metadata]
    assert ordered == sorted(set(ordered))


def test_preprocessing_roundtrip_and_saved_metadata(panels, tmp_path):
    data = prepare_ranking_data(*panels)
    data.save_artifacts(tmp_path)
    restored = InputTransforms.from_dict(json.loads((tmp_path / "input_transforms.json").read_text()))
    assert restored == data.input_transforms
    assert len(json.loads((tmp_path / "feature_schema.json").read_text())["snapshot_features"]) == 37
    assert json.loads((tmp_path / "manifest.json").read_text())["floor_train_only"] is True
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "targets.parquet"), data.targets)


def test_duplicate_keys_and_compressed_calendars_are_rejected(panels):
    features, prices, dates, config = panels
    with pytest.raises(ValueError, match="duplicate"):
        prepare_ranking_data(pd.concat([features, features.iloc[:1]]), prices, dates, config)
    with pytest.raises(ValueError, match="outside"):
        prepare_ranking_data(features, prices, dates.delete(30), config)


def test_whole_missing_session_stays_on_the_calendar(panels):
    features, prices, dates, config = panels
    features = features.loc[features.date_id.ne(dates[25])]
    prices = prices.loc[prices.date_id.ne(dates[25])]
    data = prepare_ranking_data(features, prices, dates, config)
    coverage = data.query_coverage.set_index("date_id")
    assert coverage.loc[dates[25], "input_valid_stocks"] == 0
    assert not coverage.loc[dates[25], "supervised_query"]
    assert not coverage.loc[dates[27], "supervised_query"]
    # Lookback at t=28 uses t=26,27,28, so the missing date no longer lies inside.
    assert coverage.loc[dates[28], "supervised_query"]


def test_dataset_items_do_not_mutate_shared_history(panels):
    data = prepare_ranking_data(*panels)
    original = data.datasets["train"][0].batch.inputs.temporal.clone()
    item = data.datasets["train"][0]
    item.batch.inputs.temporal.fill_(100)
    torch.testing.assert_close(data.datasets["train"][0].batch.inputs.temporal, original)


def test_targets_can_be_inverse_transformed_to_original_units(panels):
    data = prepare_ranking_data(*panels)
    labels = data.targets.loc[data.targets.return_mask]
    t = data.target_transforms
    np.testing.assert_allclose(labels.standardized_return*t.return_scale+t.return_mean, labels.return_log_h)
    np.testing.assert_allclose(labels.standardized_log_volatility*t.log_volatility_scale+t.log_volatility_mean,
                               labels.log_volatility_h)


def test_selected_dates_refit_transforms_and_floor_on_retained_train_queries(panels):
    features, prices, dates, config = panels
    chosen = {"train": dates[5:25], "validation": dates[47:55]}
    data = prepare_ranking_data(features, prices, dates, config, signal_dates=chosen)
    assert data.datasets["train"].signal_dates.equals(dates[5:25])
    assert data.datasets["validation"].signal_dates.equals(dates[47:55])
    assert data.input_transforms.fit_first_date == dates[3].date().isoformat()
    assert data.input_transforms.fit_last_date == dates[24].date().isoformat()
    kept = data.targets.loc[data.targets.split.eq("train") & data.targets.ranking_mask]
    assert set(kept.date_id) == set(dates[5:25])
    assert data.inference_config.volatility_floor == pytest.approx(
        max(config.epsilon, kept.volatility_h.quantile(config.volatility_floor_quantile)))
    # Excluding signal dates does not erase the history of retained queries.
    assert data.datasets["train"][0].batch.inputs.temporal.shape[2] == 3
    with pytest.raises(ValueError, match="Unknown split"):
        prepare_ranking_data(features, prices, dates, config, signal_dates={"typo": dates[:2]})
