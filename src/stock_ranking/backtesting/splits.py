"""Chronological signal splits with next-open target boundaries."""

from dataclasses import dataclass

import pandas as pd

from .contracts import session_calendar, session_date


@dataclass(frozen=True)
class TimeSplit:
    name: str
    start: str
    end: str

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("split name must be nonempty")
        if session_date(self.start) > session_date(self.end):
            raise ValueError("split start must not follow its end")


DEFAULT_SPLITS = (
    TimeSplit("train", "2020-01-01", "2022-12-31"),
    TimeSplit("validation", "2023-01-01", "2023-12-31"),
    TimeSplit("test", "2024-01-01", "2025-12-31"),
)


def make_split_manifest(signal_dates, sessions, *, horizon_sessions=5, splits=DEFAULT_SPLITS):
    """Calendar-only purge: an h-session label ends at open t+h+1.

    This does not build targets, fit transforms or certify price availability.
    Feature lookback may cross a split's start using already observed history.
    """
    calendar = session_calendar(sessions)
    if type(horizon_sessions) is not int or horizon_sessions < 2:
        raise ValueError("horizon_sessions must be an integer >= 2")
    splits = tuple(splits)
    if not splits or len({s.name for s in splits}) != len(splits):
        raise ValueError("splits must have unique names")
    for previous, following in zip(splits, splits[1:]):
        if session_date(previous.end) >= session_date(following.start):
            raise ValueError("splits must be chronological and non-overlapping")
    dates = [session_date(value) for value in signal_dates]
    if len(dates) != len(set(dates)) or not set(dates).issubset(set(calendar)):
        raise ValueError("signal dates must be unique US calendar sessions")
    rows = []
    for date in sorted(dates):
        index = calendar.get_loc(date)
        entry = calendar[index + 1] if index + 1 < len(calendar) else pd.NaT
        exit_index = index + horizon_sessions + 1
        label_end = calendar[exit_index] if exit_index < len(calendar) else pd.NaT
        split = next((s for s in splits if session_date(s.start) <= date <= session_date(s.end)), None)
        reason = "outside_splits" if split is None else (
            "incomplete_calendar" if pd.isna(label_end) else (
                "label_crosses_split_end" if label_end > session_date(split.end) else ""
            )
        )
        rows.append({"signal_date": date, "entry_date": entry, "label_end_date": label_end,
                     "split": split.name if split else None, "purged": bool(reason), "reason": reason})
    return pd.DataFrame(rows, columns=["signal_date", "entry_date", "label_end_date", "split", "purged", "reason"])
