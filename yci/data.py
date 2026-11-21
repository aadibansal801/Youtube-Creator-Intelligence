"""Shared, verified source parser and snapshot preparation."""
import csv
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

from .io import read_json
from .source import resolve_dataset

COUNTS = ["views", "likes", "dislikes", "comment_count"]
FLAGS = ["comments_disabled", "ratings_disabled", "video_error_or_removed"]
FIELDS = ["video_id", "trending_date", "title", "channel_title", "category_id",
          "publish_time", "tags", *COUNTS, "thumbnail_link", *FLAGS, "description"]
DAY_FLOOR = 100


@dataclass
class Dataset:
    clean: pd.DataFrame
    first: pd.DataFrame
    calendar: pd.DataFrame
    categories: list[str]
    audit: dict


class DatasetSchemaError(ValueError):
    pass


def strict_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        header = next(reader, [])
        if len(set(header)) != len(header) or not set(FIELDS) <= set(header):
            raise DatasetSchemaError("Duplicate or missing source columns")
        raw = []
        for line, row in enumerate(reader, 2):
            if len(row) != len(header):
                raise DatasetSchemaError(f"Unexpected CSV record width at record {line}")
            raw.append(row)
    if not raw:
        raise DatasetSchemaError("Empty source")
    df = pd.DataFrame(raw, columns=header)
    for name in ["video_id", "title", "channel_title"]:
        if df[name].str.strip().eq("").any():
            raise DatasetSchemaError(f"Empty required field: {name}")
    for name in ["category_id", *COUNTS]:
        pattern = r"-?[0-9]+" if name == "category_id" else r"[0-9]+"
        if not df[name].str.fullmatch(pattern).all():
            raise DatasetSchemaError(f"Expected integer: {name}")
        try:
            df[name] = df[name].astype("int64")
        except (ValueError, OverflowError) as error:
            raise DatasetSchemaError(f"Integer out of bounds: {name}") from error
    for name in FLAGS:
        df[name] = df[name].map({"TRUE": True, "FALSE": False, "true": True, "false": False})
        if df[name].isna().any():
            raise DatasetSchemaError(f"Invalid boolean: {name}")
        df[name] = df[name].astype(bool)
    if not df.trending_date.str.fullmatch(r"[0-9]{2}\.[0-9]{2}\.[0-9]{2}").all():
        raise DatasetSchemaError("Malformed recorded chart date")
    if not df.publish_time.str.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]+)?Z").all():
        raise DatasetSchemaError("Malformed UTC publication timestamp")
    try:
        df["date"] = pd.to_datetime(df.trending_date, format="%y.%d.%m", errors="raise")
        df["published"] = pd.to_datetime(df.publish_time, format="ISO8601", utc=True, errors="raise")
    except ValueError as error:
        raise DatasetSchemaError("Invalid source date or timestamp") from error
    df["source_row"] = np.arange(len(df))
    return df, len(header)


def select_snapshots(df):
    return (df.sort_values(["date", "views", "likes", "comment_count", "source_row"],
                           ascending=[True, False, False, False, True])
            .drop_duplicates(["video_id", "date"]))


def load_verified_dataset(path: Path) -> Dataset:
    directory = resolve_dataset(path)
    df, columns = strict_csv(directory / "INvideos.csv")
    items = read_json(directory / "IN_category_id.json")["items"]
    categories = {int(item["id"]): item["snippet"]["title"] for item in items}
    if len(categories) != len(items):
        raise DatasetSchemaError("Duplicate category ID")
    categories.setdefault(29, "Nonprofits & Activism")
    valid = df.video_id.str.fullmatch(r"[A-Za-z0-9_-]{11}")
    clean = select_snapshots(df.loc[valid]).copy()
    if clean.empty:
        raise DatasetSchemaError("No valid India chart records")
    dates = pd.date_range(df.date.min(), df.date.max(), name="date")
    counts = clean.groupby("date").size().reindex(dates, fill_value=0)
    recorded = dates.isin(df.date)
    calendar = pd.DataFrame({"valid_rows": counts, "source_present": recorded})
    calendar["status"] = np.select([~recorded, counts < DAY_FLOOR], ["missing", "thin"], "usable")
    first = clean.drop_duplicates("video_id").rename(columns={"date": "t0"}).copy()
    first["category"] = first.category_id.map(categories).fillna("Unknown")
    pub = first.published.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    age = (first.t0 - pub).dt.days
    first["age_days"] = age.clip(lower=0)
    audit = {
        "rows": len(df), "columns": columns, "first_date": dates[0].date().isoformat(),
        "last_date": dates[-1].date().isoformat(), "observed_dates": int(recorded.sum()),
        "calendar_dates": len(dates), "min_obs_for_day": DAY_FLOOR,
        "missing_dates": [d.date().isoformat() for d in dates[~recorded]],
        "thin_dates": {d.date().isoformat(): int(counts[d])
                       for d in dates[calendar.status.eq("thin")]},
        "invalid_ids": {key: int(value) for key, value in df.loc[~valid, "video_id"].value_counts().items()
                        if key in {"#NAME?", "#VALUE!"}},
        "malformed_rows": int((~valid).sum()), "valid_id_rows": int(valid.sum()),
        "duplicate_valid_video_dates": int(valid.sum() - len(clean)),
        "valid_video_date_rows": len(clean), "first_observed_valid_video_ids": len(first),
        "first_observed_on_first_archive_day": int(first.t0.eq(dates[0]).sum()),
        "clamped_negative_day_lag": int(age.lt(0).sum()),
        "channel_names": int(first.channel_title.nunique()),
        "min_dedup_daily_rows": int(clean.groupby("date").size().min()),
        "median_dedup_daily_rows": float(clean.groupby("date").size().median()),
        "max_dedup_daily_rows": int(clean.groupby("date").size().max()),
    }
    return Dataset(clean, first, calendar, sorted(set(categories.values()) | {"Unknown"}), audit)
