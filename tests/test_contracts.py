import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from yci import data, io, source
from yci.forecast import FEATURES, ForecastGateError, prepare_forecast, reliability, sigmoid_coefficients
from yci.radar import TaxonomyReviewError, bind_labels, weekly_grid


def test_duplicate_keeps_observed_snapshot():
    candidates = pd.DataFrame({
        "video_id": ["abcdefghijk"]*3, "date": ["2018-04-06"]*3,
        "views": [100, 102, 102], "likes": [96, 2, 5], "comment_count": [50, 4, 1],
        "source_row": [0, 1, 2], "title": ["lower views", "lower likes", "winner"],
    })
    for rows in (candidates, candidates.iloc[::-1]):
        assert data.select_snapshots(rows).iloc[0].title == "winner"
    tied = candidates.assign(views=10, likes=10, comment_count=10)
    assert data.select_snapshots(tied.iloc[::-1]).iloc[0].source_row == 0


def test_parser_rejects_duplicate_header_invalid_flags_and_empty_title(tmp_path):
    path = tmp_path / "source.csv"
    row = {name: "" for name in data.FIELDS}
    row.update(video_id="abcdefghijk", trending_date="18.18.05", title="Title", channel_title="Channel",
               category_id="1", publish_time="2018-05-12T17:00:00Z")
    row.update({name: "0" for name in data.COUNTS})
    row.update({name: "FALSE" for name in data.FLAGS})
    for field, bad in [("likes", "-1"), ("views", "inf"), ("publish_time", "2018-05-12 17:00"),
                       ("trending_date", "18.31.02"), ("ratings_disabled", "unknown"), ("title", " ")]:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, data.FIELDS)
            writer.writeheader()
            writer.writerow({**row, field: bad})
        with pytest.raises(data.DatasetSchemaError):
            data.strict_csv(path)
    path.write_text(",".join([*data.FIELDS, "title"]), encoding="utf-8")
    with pytest.raises(data.DatasetSchemaError, match="Duplicate"):
        data.strict_csv(path)


def test_loader_validates_before_parse(tmp_path, monkeypatch):
    raw = tmp_path / "data/datasets" / source.DATASET_ID
    raw.mkdir(parents=True)
    io.write_json(raw.parents[1] / "current.json", {"dataset_id": source.DATASET_ID})
    io.write_json(raw / "complete.json", source.COMPLETION)
    for name in source.HASHES:
        (raw / name).write_bytes(b"modified")
    monkeypatch.setattr(data, "strict_csv", lambda *args: pytest.fail("Parsed before verifying source"))
    with pytest.raises(source.DatasetIntegrityError, match="SHA-256"):
        data.load_verified_dataset(raw.parents[1] / "raw")


def test_installer_interruption_and_reuse(tmp_path, monkeypatch):
    import zipfile

    archive = tmp_path / "original.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for filename in source.HASHES:
            zipped.writestr(filename, "verified bytes")
    fixtures = tmp_path / "member"
    fixtures.write_bytes(b"verified bytes")
    hashes = dict.fromkeys(source.HASHES, io.digest(fixtures))
    monkeypatch.setattr(source, "HASHES", hashes)
    raw = tmp_path / "data/raw"
    real_replace = io.os.replace
    with monkeypatch.context() as patch:
        patch.setattr(io.os, "replace", lambda *args: (_ for _ in ()).throw(OSError("interrupted")))
        with pytest.raises(OSError, match="interrupted"):
            source.install_dataset(raw, archive)
        with pytest.raises(source.DatasetIntegrityError, match="unavailable"):
            source.resolve_dataset(raw)
    installed = source.install_dataset(raw, archive)
    archive.unlink()
    assert source.install_dataset(raw) == installed
    assert source.resolve_dataset(raw) == installed
    before = (raw.parent / "current.json").read_bytes()
    monkeypatch.setattr(io.os, "replace", lambda *args: (_ for _ in ()).throw(OSError("interrupted")))
    with pytest.raises(OSError):
        source.install_dataset(raw)
    assert io.os.replace is not real_replace
    assert (raw.parent / "current.json").read_bytes() == before


def model_fixture():
    dates = pd.date_range("2018-01-01", periods=60)
    first = pd.DataFrame({
        "video_id": ["aaaaaaaaaaa", "bbbbbbbbbbb", "ccccccccccc"], "t0": [dates[25], dates[33], dates[33]],
        "channel_title": ["X", "X", "X"], "category": ["Music"]*3, "age_days": [0, 2, 3],
        "comments_disabled": [False, True, False], "ratings_disabled": [False, True, False],
        "video_error_or_removed": [False]*3, "views": [100]*3, "likes": [10]*3, "comment_count": [3]*3,
    })
    clean = first[["video_id", "t0"]].rename(columns={"t0": "date"})
    more = pd.DataFrame({"video_id": ["bbbbbbbbbbb"]*2, "date": [dates[34], dates[38]]})
    return data.Dataset(pd.concat([clean, more]), first,
                        pd.DataFrame({"status": "usable", "source_present": True}, index=dates), ["Music"], {})


def test_temporal_features_censoring_and_late_rows():
    fixture = model_fixture()
    features, labels, _ = prepare_forecast(fixture)
    assert list(features) == FEATURES
    assert "outcome" not in features and "label_end" not in features
    assert features.loc["bbbbbbbbbbb", "log_like_ratio"] == 0
    assert features.log_channel_entries_28d.tolist() == pytest.approx([np.log(2), np.log(2)])
    assert labels.loc["bbbbbbbbbbb", ["observed_days", "outcome", "reentry"]].tolist() == [3, 1, True]
    fixture.clean = pd.concat([fixture.clean, pd.DataFrame({"video_id": ["bbbbbbbbbbb"],
                                                          "date": [fixture.calendar.index[50]]})])
    changed, observed, _ = prepare_forecast(fixture)
    pd.testing.assert_frame_equal(features, changed)
    pd.testing.assert_frame_equal(labels, observed)
    for offset in (26, 40):
        fixture.calendar.iloc[offset, 0] = "thin"
        assert prepare_forecast(fixture)[0].empty
        fixture.calendar.iloc[offset, 0] = "usable"


def test_reliability_ties_and_reject_invalid_calibration():
    y = [0, 1]*5
    bins = reliability(y, [.15]*6 + [.8]*4)
    assert [b["n"] for b in bins] == [6, 4]
    assert all(b["wilson_low"] <= b["observed_rate"] <= b["wilson_high"] for b in bins)
    for slope, intercept in [(0, 0), (-1, 0), (np.inf, 0), (1, np.nan)]:
        with pytest.raises(ForecastGateError):
            sigmoid_coefficients(SimpleNamespace(coef_=np.array([[slope]]), intercept_=np.array([intercept])))


def test_history_fixture():
    start = pd.Timestamp("2018-01-08")
    index = pd.date_range(start, periods=49)
    calendar = pd.DataFrame({"status": "usable", "source_present": True}, index=index)
    calendar.loc["2018-02-15", "status"] = "thin"
    weeks = pd.date_range(start, periods=6, freq="W-MON")
    raw = pd.DataFrame([(week, topic, f"C{i % 5}") for j, week in enumerate(weeks)
                        for i, topic in enumerate([1]*(5 if j == 4 else 2) + [2] + [-1]*7)],
                       columns=["week", "topic", "channel_title"])
    grid = weekly_grid(raw, calendar, "tax", {1: "Reviewed", 3: "Zero"})
    rows = {(r["week_start"], r["label"]): r for r in grid}
    reviewed = rows["2018-02-05", "Reviewed"]
    assert reviewed["denominator"] == 13
    assert reviewed["expected"] == pytest.approx(13 * 8/40)
    assert reviewed["momentum"] == pytest.approx(np.log(7/(2+13*8/40)))
    assert reviewed["reason"] == "eligible"
    assert rows["2018-02-05", "Zero"]["share"] == 0
    assert rows["2018-02-05", "Zero"]["largest_share"] is None
    assert rows["2018-02-12", "Reviewed"]["count"] is None
    assert rows["2018-02-12", "Reviewed"]["reason"] == "incomplete_week"
    assert rows["2018-02-19", "Reviewed"]["reason"] == "empty_denominator"
    empty = weekly_grid(raw, calendar, "tax", {})
    assert all(r["reason"] != "eligible" for r in empty)


def test_taxonomy_refuses_changed_fingerprint():
    path = Path(__file__).resolve().parents[1] / "configs/topics_reviewed.json"
    with pytest.raises(TaxonomyReviewError, match="fingerprint"):
        bind_labels(path, "different-model", {})
