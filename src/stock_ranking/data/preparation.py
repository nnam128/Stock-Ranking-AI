"""Join the data contract end-to-end without fitting on validation or test."""

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stock_ranking.features import make_feature_schema
from stock_ranking.features.contracts import SCALED_FEATURES, OPTIONAL_FEATURE_NAMES
from stock_ranking.features.model_inputs import add_optional_model_inputs
from stock_ranking.inference import FeatureSchema, InferenceConfig, TargetTransforms
from stock_ranking.models import ModelConfig

from .config import DateSplit, RankingDataConfig
from .dataset import RankingBatchSource, RankingDataset, RankingValidationSource, RankingPredictionSource, make_loader
from .preprocessing import InputTransforms, fit_input_transforms, fit_target_transforms
from .targets import dense_relevance, forward_targets


@dataclass
class PreparedRankingData:
    config: RankingDataConfig
    feature_schema: FeatureSchema
    input_transforms: InputTransforms
    target_transforms: TargetTransforms
    inference_config: InferenceConfig
    datasets: dict[str, RankingDataset]
    targets: pd.DataFrame
    query_coverage: pd.DataFrame
    summary: pd.DataFrame
    provenance: dict

    def model_config(self, **architecture):
        return ModelConfig(temporal_features=len(self.feature_schema.temporal_features),
                           snapshot_features=len(self.feature_schema.snapshot_features), **architecture)

    def loader(self, split="train", *, batch_size=None, epoch=1, num_workers=0, validation=False):
        return make_loader(self.datasets[split], batch_size=self.config.batch_size if batch_size is None else batch_size,
                           shuffle=split == "train" and not validation, seed=self.config.seed,
                           epoch=epoch, num_workers=num_workers, validation=validation)

    def train_source(self, *, batch_size=None, num_workers=0):
        return RankingBatchSource(self.datasets["train"], batch_size=self.config.batch_size if batch_size is None else batch_size,
                                  seed=self.config.seed, num_workers=num_workers)

    def validation_source(self, split="validation", *, batch_size=None, num_workers=0):
        if split == "train":
            raise ValueError("Use a held-out split for final-ranking validation")
        return RankingValidationSource(self.datasets[split], batch_size=self.config.batch_size if batch_size is None else batch_size,
                                       num_workers=num_workers)

    def prediction_source(self, split="validation", *, batch_size=None):
        partition = next((s for s in self.config.splits if s.name == split), None)
        if partition is None:
            raise ValueError(f"Unknown prediction split: {split}")
        return RankingPredictionSource(self.datasets[split], start=partition.start, end=partition.end,
                                       min_input_stocks=self.config.min_input_stocks,
                                       batch_size=self.config.batch_size if batch_size is None else batch_size)

    def save_artifacts(self, output_dir):
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        self.targets.to_parquet(output / "targets.parquet", index=False)
        self.query_coverage.to_csv(output / "query_coverage.csv", index=False)
        self.summary.to_csv(output / "split_summary.csv", index=False)
        payloads = {
            "config.json": asdict(self.config),
            "feature_schema.json": asdict(self.feature_schema),
            "input_transforms.json": self.input_transforms.to_dict(),
            "target_transforms.json": asdict(self.target_transforms),
            "inference_config.json": asdict(self.inference_config),
            "splits.json": {s.name: {
                "start": s.start, "end": s.end,
                "signal_dates": self.datasets[s.name].signal_dates.strftime("%Y-%m-%d").tolist(),
            } for s in self.config.splits},
            "manifest.json": {
                "format_version": 1, "market": self.config.market,
                "tickers": self.config.tickers, "feature_ids": self.config.feature_ids,
                "source": self.provenance,
                "target_policy": "open t+1 to open t+h+1; h log steps; std(ddof=1)*sqrt(h)",
                "log_volatility": "log(max(realized_volatility, epsilon))",
                "relevance": "ascending dense rank(q)-1; linear gain; exact ties share a label",
                "risk_free_policy": "fixed horizon log return known at signal time",
                "purge_policy": "label_end_date <= own split end; all tickers share one date partition",
                "input_policy": "train-only z-score; C01/C02/C03/C05 refitted from raw T01/T02/T03/T04",
                "fit_first_date": self.input_transforms.fit_first_date,
                "fit_last_date": self.input_transforms.fit_last_date,
                "floor_quantile": self.config.volatility_floor_quantile,
                "floor_fit_label_count": int((self.targets.split.eq("train") & self.targets.ranking_mask).sum()),
                "floor_train_only": True,
            },
        }
        optional = {name: OPTIONAL_FEATURE_NAMES[name] for name in self.config.feature_ids if name in OPTIONAL_FEATURE_NAMES}
        if optional:
            payloads["manifest.json"]["optional_model_inputs"] = {
                "features": optional,
                "ohlcv": "log stored positive O/H/L/C and log1p nonnegative valid volume, then train-only z-score",
                "ranks": "(average ascending rank - 1)/(available stocks - 1), each market/date, ties averaged; singleton .5",
                "rank_sources": "R01..R10 use current T01..T10, never forward targets or target masks",
                "normalization": "Same retained-train fit histories as the base features"}
        for name, payload in payloads.items():
            (output / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")


def _validated_panel(frame, config, sessions, name):
    frame = frame.copy()
    required = {"market", "ticker_id", "date_id"}
    if required-set(frame.columns):
        raise ValueError(f"{name}: missing key columns")
    frame["date_id"] = pd.to_datetime(frame.date_id, errors="raise")
    if frame.date_id.dt.tz is not None or frame[list(required)].isna().any().any():
        raise ValueError(f"{name}: missing keys or timezone-aware dates")
    if not frame.market.eq(config.market).all() or set(frame.ticker_id.unique()) != set(config.tickers):
        raise ValueError(f"{name}: market/universe must match the configured tickers exactly")
    if frame.duplicated(["date_id", "ticker_id"]).any():
        raise ValueError(f"{name}: duplicate ticker-date keys")
    if not frame.date_id.isin(sessions).all():
        raise ValueError(f"{name}: dates outside the supplied trading calendar")
    return frame


def prepare_ranking_data(features, prices, sessions, config=None, *, signal_dates=None):
    config = config or RankingDataConfig()
    selected_dates = {}
    for name, values in (signal_dates or {}).items():
        if name not in {s.name for s in config.splits}:
            raise ValueError(f"Unknown split in signal-date selection: {name}")
        dates = pd.DatetimeIndex(values)
        if dates.tz is not None or dates.has_duplicates or dates.isna().any():
            raise ValueError("Selected signal dates must be unique, nonmissing and timezone-naive")
        selected_dates[name] = dates
    sessions = pd.DatetimeIndex(sessions)
    if (sessions.empty or sessions.isna().any() or sessions.has_duplicates
            or sessions.tz is not None or not sessions.is_monotonic_increasing):
        raise ValueError("Supply a unique, increasing, timezone-naive trading calendar")
    features = _validated_panel(features, config, sessions, "features")
    features = add_optional_model_inputs(features, config.feature_ids)
    prices = _validated_panel(prices, config, sessions, "prices")
    schema = make_feature_schema(config.lookback, feature_ids=config.feature_ids)
    tickers = config.tickers
    grid = pd.MultiIndex.from_product([sessions, tickers], names=["date_id", "ticker_id"])
    frame = features.set_index(["date_id", "ticker_id"]).reindex(grid).reset_index()
    frame["market"] = config.market
    shape = (len(sessions), len(tickers))

    temporal_sources = [SCALED_FEATURES.get(n, n) for n in schema.temporal_features]
    snapshot_sources = [SCALED_FEATURES.get(n, n) for n in schema.snapshot_features]
    if set(temporal_sources+snapshot_sources)-set(frame.columns):
        raise ValueError("Feature file is missing a selected raw feature source")
    known_row = np.ones(len(frame), dtype=bool)
    for flag, expected in (("observed_row", True), ("price_valid", True), ("adj_close_valid", True),
                           ("volume_valid", True), ("query_eligible", True),
                           ("duplicate_conflict", False), ("missing_session", False)):
        if flag in frame:
            known_row &= frame[flag].astype("boolean").fillna(not expected).eq(expected).to_numpy(dtype=bool)
    time_valid = np.isfinite(frame[temporal_sources].to_numpy(dtype=float, na_value=np.nan)).all(axis=1).reshape(shape)
    time_valid &= known_row.reshape(shape)
    history_valid = pd.DataFrame(time_valid).rolling(config.lookback, min_periods=config.lookback).sum().eq(config.lookback).to_numpy()
    snapshot_valid = np.isfinite(frame[snapshot_sources].to_numpy(dtype=float, na_value=np.nan)).all(axis=1).reshape(shape)
    snapshot_valid &= known_row.reshape(shape)
    input_mask = history_valid & snapshot_valid
    raw = forward_targets(prices, sessions, tickers, horizon=config.horizon, epsilon=config.epsilon)
    returns = raw.return_log_h.to_numpy().reshape(shape)
    volatility = raw.volatility_h.to_numpy().reshape(shape)
    log_volatility = raw.log_volatility_h.to_numpy().reshape(shape)
    raw_return_mask = np.isfinite(returns)
    raw_volatility_mask = np.isfinite(log_volatility)
    available_labels = input_mask & raw_return_mask & raw_volatility_mask
    label_ends = pd.DatetimeIndex(raw.label_end_date.to_numpy().reshape(shape)[:, 0])
    input_eligible = input_mask.sum(axis=1) >= config.min_input_stocks
    enough_labels = available_labels.sum(axis=1) >= config.min_labelled_stocks
    split_names = np.full(len(sessions), "unassigned", dtype=object)
    eligible = np.zeros(len(sessions), dtype=bool)
    boundary_ok = np.zeros(len(sessions), dtype=bool)
    split_positions = {}
    summaries = []
    for split in config.splits:
        inside = (sessions >= pd.Timestamp(split.start)) & (sessions <= pd.Timestamp(split.end))
        within_boundary = label_ends.notna() & (label_ends <= pd.Timestamp(split.end))
        split_names[inside] = split.name
        boundary_ok[inside] = within_boundary[inside]
        allowed = sessions.isin(selected_dates[split.name]) if split.name in selected_dates else np.ones(len(sessions), dtype=bool)
        keep = inside & within_boundary & input_eligible & enough_labels & allowed
        eligible |= keep
        split_positions[split.name] = np.flatnonzero(keep)
        summaries.append({
            "split": split.name, "start": split.start, "end": split.end,
            "input_queries": int((inside & input_eligible).sum()),
            "purged_boundary_queries": int((inside & input_eligible & label_ends.notna()
                                             & (label_ends > pd.Timestamp(split.end))).sum()),
            "immature_queries": int((inside & input_eligible & label_ends.isna()).sum()),
            "insufficient_label_queries": int((inside & input_eligible & within_boundary & ~enough_labels).sum()),
            "supervised_queries": int(keep.sum()),
            "excluded_by_date_selection": int((inside & within_boundary & input_eligible & enough_labels & ~allowed).sum()),
            "first_signal": sessions[keep].min().date().isoformat() if keep.any() else None,
            "last_signal": sessions[keep].max().date().isoformat() if keep.any() else None,
        })
    train_positions = split_positions["train"]
    if not len(train_positions):
        raise ValueError("No train queries survive input eligibility, label availability and purging")

    # Fit on dates actually used in train histories, never on purged later inputs.
    train_split = config.splits[0]
    fit_positions = np.unique(np.concatenate([
        np.arange(i-config.lookback+1, i+1) for i in train_positions
    ]))
    fit_dates = sessions[fit_positions]
    fit_dates = fit_dates[(fit_dates >= pd.Timestamp(train_split.start)) & (fit_dates <= pd.Timestamp(train_split.end))]
    input_transforms = fit_input_transforms(frame.loc[known_row], config.feature_ids, fit_dates, epsilon=config.epsilon)
    transformed = input_transforms.transform(frame)
    time_array = transformed[list(schema.temporal_features)].to_numpy(dtype=np.float32, na_value=np.nan).reshape(*shape, -1)
    snapshot_array = transformed[list(schema.snapshot_features)].to_numpy(dtype=np.float32, na_value=np.nan).reshape(*shape, -1)
    time_finite = np.isfinite(frame[temporal_sources].to_numpy(dtype=float, na_value=np.nan)).reshape(time_array.shape)
    snapshot_finite = np.isfinite(frame[snapshot_sources].to_numpy(dtype=float, na_value=np.nan)).reshape(snapshot_array.shape)
    if ((time_finite & ~np.isfinite(time_array)).any()
            or (snapshot_finite & ~np.isfinite(snapshot_array)).any()):
        raise ValueError("Input transformation overflow")

    train_rows = np.zeros(len(sessions), dtype=bool)
    train_rows[train_positions] = True
    train_labels = train_rows[:, None] & available_labels
    floor = max(config.epsilon, float(np.quantile(volatility[train_labels], config.volatility_floor_quantile)))
    return_mask = input_mask & raw_return_mask & eligible[:, None]
    volatility_mask = input_mask & raw_volatility_mask & eligible[:, None]
    ranking_mask = return_mask & volatility_mask
    scores = (returns-config.risk_free_return) / np.maximum(volatility, floor)
    relevance = dense_relevance(pd.DataFrame(scores), pd.DataFrame(ranking_mask)).to_numpy()
    transforms = fit_target_transforms(returns, log_volatility, train_rows[:, None] & return_mask,
                                       train_rows[:, None] & volatility_mask, epsilon=config.epsilon)
    normalized_return = ((returns-transforms.return_mean)/transforms.return_scale)
    normalized_vol = ((log_volatility-transforms.log_volatility_mean)/transforms.log_volatility_scale)
    normalized_return = np.where(return_mask, normalized_return, np.nan)
    normalized_vol = np.where(volatility_mask, normalized_vol, np.nan)
    inference = InferenceConfig(config.horizon, config.top_k, floor, config.fusion_weight)
    datasets = {name: RankingDataset(
        temporal=time_array, snapshot=snapshot_array, input_mask=input_mask,
        returns=normalized_return, log_volatility=normalized_vol, relevance=relevance,
        return_mask=return_mask, volatility_mask=volatility_mask, ranking_mask=ranking_mask,
        dates=sessions, tickers=tickers, positions=positions, lookback=config.lookback,
        label_end_dates=label_ends, risk_free_return=config.risk_free_return,
    ) for name, positions in split_positions.items()}
    targets = raw.assign(market=config.market)
    for name, values in (("q", np.where(ranking_mask, scores, np.nan)), ("relevance", relevance),
                          ("standardized_return", normalized_return), ("standardized_log_volatility", normalized_vol),
                          ("return_mask", return_mask), ("log_volatility_mask", volatility_mask),
                          ("ranking_mask", ranking_mask), ("input_mask", input_mask)):
        targets[name] = values.reshape(-1)
    targets["split"] = np.repeat(split_names, len(tickers))
    targets["supervised_query"] = np.repeat(eligible, len(tickers))
    coverage = pd.DataFrame({
        "date_id": sessions, "split": split_names, "label_end_date": label_ends,
        "input_valid_stocks": input_mask.sum(axis=1),
        "labelled_stocks": available_labels.sum(axis=1),
        "input_eligible": input_eligible, "within_split_boundary": boundary_ok,
        "supervised_query": eligible,
    })
    return PreparedRankingData(config, schema, input_transforms, transforms, inference, datasets,
                               targets, coverage, pd.DataFrame(summaries), {})


def load_ranking_data(config_path, *, dataset_overrides=None, signal_dates=None):
    """Read prepared Parquet files; no network or notebook state is required."""
    import exchange_calendars as xcals
    path = Path(config_path).resolve()
    root = next((p for p in path.parents if (p / "pyproject.toml").is_file()), None)
    if root is None:
        raise ValueError("Data config must live inside the repository")
    payload = json.loads(path.read_text(encoding="utf-8"))
    config = RankingDataConfig.from_json(path)
    if dataset_overrides:
        overrides = dict(dataset_overrides)
        if "splits" in overrides:
            overrides["splits"] = tuple(DateSplit(**s) if isinstance(s, dict) else s for s in overrides["splits"])
        config = replace(config, **overrides)
    if config.market != "US":
        raise ValueError("File loader currently supports the US/XNYS calendar only")
    paths = {name: root / payload[name] for name in ("features_path", "prices_path")}
    features, prices = (pd.read_parquet(paths[name]) for name in ("features_path", "prices_path"))
    sessions = xcals.get_calendar("XNYS").sessions_in_range(prices.date_id.min(), prices.date_id.max())
    if sessions.tz is not None:
        sessions = sessions.tz_localize(None)
    prepared = prepare_ranking_data(features, prices, sessions, config, signal_dates=signal_dates)
    prepared.provenance = {name: {"path": str(p.relative_to(root)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                           for name, p in {**paths, "config_path": path}.items()}
    feature_manifest = paths["features_path"].parent / "feature_manifest.json"
    if feature_manifest.exists():
        prepared.provenance["feature_manifest"] = json.loads(feature_manifest.read_text(encoding="utf-8"))
    if dataset_overrides:
        prepared.provenance["dataset_overrides"] = dataset_overrides
    if signal_dates is not None:
        prepared.provenance["selected_signal_dates"] = {
            name: pd.DatetimeIndex(values).strftime("%Y-%m-%d").tolist()
            for name, values in signal_dates.items()
        }
    return prepared
