"""Release schema and the read-only release trust boundary."""
import csv
from dataclasses import dataclass
from datetime import date, timedelta
import math
from pathlib import Path
import re

from scipy.special import expit

from .forecast import CAL, CONTRIBUTIONS, FEATURES, FOLDS, PROBABILITIES, TEST, public_metrics, reliability
from .io import digest, fingerprint, read_json
from .radar import ANCHOR, REASONS
from .source import SOURCE

VERSION = 3
ROOT = Path(__file__).resolve().parents[1]
HEX = re.compile(r"[a-f0-9]{64}")
ISO = re.compile(r"\d{4}-\d{2}-\d{2}")
CATEGORY_FIELDS = {"training", "calibration", "evaluation", "supported"}
METRIC_FIELDS = {"ap", "brier", "roc_auc", "log_loss"}
AUDIT_FIELDS = {
    "rows", "columns", "first_date", "last_date", "observed_dates", "calendar_dates",
    "min_obs_for_day", "missing_dates", "thin_dates", "invalid_ids", "malformed_rows",
    "valid_id_rows", "duplicate_valid_video_dates", "valid_video_date_rows", "first_observed_valid_video_ids",
    "first_observed_on_first_archive_day", "clamped_negative_day_lag", "channel_names",
    "min_dedup_daily_rows", "median_dedup_daily_rows", "max_dedup_daily_rows", "warmup_excluded",
    "right_censored_after_warmup", "gap_excluded_after_warmup_and_right", "removed_excluded_after_other_filters",
    "eligible_videos", "eligible_positives", "eligible_rows_with_incomplete_channel_lookback",
}
SCHEMAS = {
    "coverage.csv": {"date": "date", "valid_rows": "int", "status": "text"},
    "topic_week.csv": {"week_start": "date", "topic_id": "text", "label": "text",
                       "count": "int?", "denominator": "int?", "expected": "float?", "prior_share": "float?",
                       "share": "float?", "contributors": "int?", "largest_share": "float?",
                       "momentum": "float?", "reason": "text", "observed_days": "int", "usable_days": "int",
                       "comparison_weeks": "dates"},
    "replays.csv": {"case_id": "text", "t0": "date", "category": "text",
                    "probability": "float", "category_probability": "float", "b1_probability": "float",
                    "constant_probability": "float", "observed_days": "int", "outcome": "int",
                    "margin": "float", "calibrated_logit": "float", "reference_logit": "float",
                    **{name: "float" for name in CONTRIBUTIONS}},
}
KEYS = {"coverage.csv": ("date",), "topic_week.csv": ("week_start", "topic_id"), "replays.csv": ("case_id",)}
ARTIFACTS = {*SCHEMAS, "evidence.json", "scorer.json"}
MANIFEST_FIELDS = {"schema_version", "source", "configuration", "configuration_hash", "taxonomy_id",
                   "build_revision", "code_hash", "dependency_lock_hash", "runtime", "artifacts"}
CREDENTIAL = re.compile(r"AIza[A-Za-z0-9_-]{35}|(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{20,}"
                        r"|sk-(?:proj-)?[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16}"
                        r"|-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----)")


class ReleaseValidationError(ValueError):
    pass


@dataclass
class Release:
    manifest: dict
    coverage: list[dict]
    weeks: list[dict]
    replays: list[dict]
    evidence: dict
    scorer: dict


def require(condition, reason):
    if not condition:
        raise ReleaseValidationError(reason)


def fields(value, expected):
    require(isinstance(value, dict) and set(value) == set(expected), "Unexpected public JSON fields")


def is_date(value):
    return bool(ISO.fullmatch(value)) and date.fromisoformat(value).isoformat() == value


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def probability(value):
    return finite(value) and 0 <= value <= 1


def natural(value):
    return type(value) is int and value >= 0


def close(left, right, tolerance=1e-10):
    return abs(left - right) <= tolerance


def check_json_parity(actual, expected, reason):
    if isinstance(expected, dict):
        fields(actual, expected)
        for key, value in expected.items():
            check_json_parity(actual[key], value, reason)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), reason)
        for left, right in zip(actual, expected, strict=True):
            check_json_parity(left, right, reason)
    elif type(expected) is float:
        require(finite(actual) and close(actual, expected), reason)
    else:
        require(type(actual) is type(expected) and actual == expected, reason)


def code_hash(root=ROOT):
    paths = [root / "app.py", root / "fetch_data.py", *sorted((root / "yci").glob("*.py"))]
    return fingerprint({p.relative_to(root).as_posix(): digest(p) for p in paths})


def read_rows(path):
    schema = SCHEMAS[path.name]
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        require(next(reader, []) == list(schema), f"Invalid columns in {path.name}")
        result = []
        for values in reader:
            require(len(values) == len(schema), f"Invalid row shape in {path.name}")
            record = {}
            for (name, kind), value in zip(schema.items(), values, strict=True):
                if kind.endswith("?") and value == "":
                    record[name] = None
                elif kind.startswith("int"):
                    require(bool(re.fullmatch(r"0|[1-9][0-9]*", value)), f"Invalid integer field {name}")
                    record[name] = int(value)
                elif kind.startswith("float"):
                    record[name] = float(value)
                    require(finite(record[name]), f"Nonfinite decimal field {name}")
                else:
                    require(kind == "dates" or bool(value.strip()), f"Empty field {name}")
                    if kind == "date":
                        require(is_date(value), f"Invalid date field {name}")
                    if kind == "dates" and value:
                        require(all(is_date(item) for item in value.split("|")), f"Invalid date list {name}")
                    record[name] = value
            result.append(record)
    keys = [tuple(row[key] for key in KEYS[path.name]) for row in result]
    require(keys == sorted(set(keys)), f"Duplicate or unordered natural key in {path.name}")
    return result


def verify_coverage(coverage, audit):
    require(bool(coverage), "Coverage is empty")
    by_date = {date.fromisoformat(r["date"]): r for r in coverage}
    start, end = min(by_date), max(by_date)
    require(len(by_date) == (end-start).days+1, "Coverage calendar is discontinuous")
    missing, thin = [], {}
    for row in coverage:
        n, day, status = row["valid_rows"], row["date"], row["status"]
        if status == "missing":
            require(n == 0, "Missing day has records")
            missing.append(day)
        elif n < 100:
            require(status == "thin", "Invalid thin day")
            thin[day] = n
        else:
            require(status == "usable", "Invalid usable day")
    check_json_parity([audit[key] for key in ("first_date", "last_date", "calendar_dates",
                                             "observed_dates", "missing_dates", "thin_dates",
                                             "valid_video_date_rows")],
                      [start.isoformat(), end.isoformat(), len(coverage), len(coverage)-len(missing),
                       missing, thin, sum(r["valid_rows"] for r in coverage)], "Coverage reconciliation failed")
    require(audit["valid_id_rows"] + audit["malformed_rows"] == audit["rows"]
            and audit["valid_id_rows"] - audit["duplicate_valid_video_dates"] == audit["valid_video_date_rows"]
            and sum(audit[k] for k in ["warmup_excluded", "right_censored_after_warmup",
                                      "gap_excluded_after_warmup_and_right", "removed_excluded_after_other_filters",
                                      "eligible_videos"]) == audit["first_observed_valid_video_ids"],
            "Source audit totals disagree")
    return by_date


def verify_weeks(rows, coverage, manifest, radar):
    tax = manifest["taxonomy_id"]
    reviews = radar["reviews"]
    labels = {f"{tax}:other": "Other topics", f"{tax}:unassigned": "Unassigned"}
    for review in reviews:
        fields(review, {"cluster", "label", "series", "sample", "relevant"})
        key = f"{tax}:{review['cluster']}"
        require(natural(review["cluster"]) and review["cluster"] < 36 and key not in labels
                and isinstance(review["label"], str) and review["label"].strip()
                and review["label"] not in labels.values() and type(review["series"]) is bool
                and natural(review["sample"]) and natural(review["relevant"])
                and 10 <= review["sample"] <= 20 and .8 <= review["relevant"]/review["sample"] <= 1,
                "Invalid published topic review")
        labels[key] = review["label"]
    start, end = min(coverage), max(coverage)
    day = timedelta(days=1)
    week = timedelta(days=7)
    mondays = [start + offset*day for offset in range((end-start).days+1) if (start+offset*day).weekday() == 0]
    display = [w for w in mondays if w.isoformat() >= ANCHOR]
    indexed = {(r["week_start"], r["topic_id"]): r for r in rows}
    require(indexed.keys() == {(w.isoformat(), key) for w in display for key in labels},
            "Incomplete topic-week grid")
    full, diagnostics = [], {}
    for w in mondays:
        days = [coverage.get(w+i*day, {}).get("status", "missing") for i in range(7)]
        diagnostics[w] = (sum(status != "missing" for status in days), days.count("usable"))
        if diagnostics[w][1] == 7:
            full.append(w)
    card_weeks = set()
    nullable = ("count", "denominator", "expected", "prior_share", "share", "contributors", "largest_share", "momentum")
    for w in display:
        group = [indexed[w.isoformat(), key] for key in labels]
        is_full = w in full
        comps = [v.isoformat() for v in full if w-6*week <= v < w][-4:] if is_full else []
        n_total = group[0]["denominator"]
        if is_full:
            require(n_total is not None and all(row["count"] is not None for row in group)
                    and sum(row["count"] for row in group) == n_total, "Topic counts do not partition entrants")
        expected_shares = []
        for row in group:
            key, n, n_names, largest = (row[k] for k in ("topic_id", "count", "contributors", "largest_share"))
            require(row["label"] == labels[key] and row["comparison_weeks"] == "|".join(comps)
                    and (row["observed_days"], row["usable_days"]) == diagnostics[w]
                    and row["denominator"] == n_total, "Topic identity or coverage disagreement")
            prior, expected, momentum = (row[k] for k in ("prior_share", "expected", "momentum"))
            if not is_full:
                require(all(row[k] is None for k in nullable), "Incomplete week must have null analytics")
                reason = REASONS[0]
            else:
                require(n_names is not None and 0 <= n_names <= n
                        and (largest is None if n == 0 else probability(largest) and n_names > 0 and
                             1/n_names - 1e-12 <= largest <= 1), "Invalid contributor counts")
                share = row["share"]
                require((share is None if not n_total else probability(share) and close(share, n/n_total)),
                        "Invalid current share")
                enough = prior is not None
                if enough:
                    require(len(comps) == 4 and probability(prior) and finite(expected)
                            and close(expected, prior*n_total), "Invalid comparison analytics")
                    expected_shares.append(prior)
                    if n_total:
                        require(finite(momentum) and close(momentum, math.log((n+2)/(expected+2))),
                                "Invalid momentum")
                    else:
                        require(momentum is None, "Empty denominator must have null momentum")
                    if all(comp >= ANCHOR for comp in comps):
                        previous = [indexed[comp, key] for comp in comps]
                        total = sum(r["denominator"] for r in previous)
                        require(total > 0 and close(prior, sum(r["count"] for r in previous)/total),
                                "Prior share does not match earlier weeks")
                else:
                    require(expected is None and momentum is None, "Unsupported comparison analytics")
                    if len(comps) == 4 and all(comp >= ANCHOR for comp in comps):
                        require(not sum(indexed[comp, key]["denominator"] for comp in comps),
                                "Missing comparison analytics")
                reason = next(code for condition, code in zip((
                    not n_total, not enough, key.endswith((":other", ":unassigned")),
                    n < 5 or n_names < 3, largest is not None and largest > .5,
                    momentum is not None and momentum <= 0, True), REASONS[1:], strict=True) if condition)
            require(row["reason"] == reason, "Invalid ranking eligibility reason")
            if reason == "eligible":
                card_weeks.add(w.isoformat())
        require(not expected_shares or (len(expected_shares) == len(group) and close(sum(expected_shares), 1)),
                "Invalid partition of historical topic shares")
    require(radar["reviewed_topics"] == len(reviews) and radar["weeks_with_rising_cards"] == len(card_weeks)
            and radar["latest_example"] == max(card_weeks, default=None), "Radar summary does not match grid")


def verify_splits(forecast, rows):
    def split(info):
        fields(info, {"requested", "actual", "latest_label_end", "n", "positives", "membership_hash"})
        actual = info["actual"]
        require(len(actual) == 2 and all(is_date(v) for v in actual) and actual[0] <= actual[1]
                and len(info["requested"]) == 2
                and all(v is None or is_date(v) for v in info["requested"])
                and natural(info["n"]) and natural(info["positives"]) and info["positives"] <= info["n"]
                and bool(HEX.fullmatch(info["membership_hash"]))
                and (date.fromisoformat(actual[1])+timedelta(days=7)).isoformat() == info["latest_label_end"],
                "Invalid split definition")
    def metric_map(metrics):
        fields(metrics, PROBABILITIES)
        for value in metrics.values():
            fields(value, METRIC_FIELDS)
            require(all(probability(value[k]) for k in ("ap", "brier", "roc_auc"))
                    and finite(value["log_loss"]) and value["log_loss"] >= 0, "Invalid metric")
    fields(forecast["splits"], {"training", "calibration", "evaluation"})
    fit, cal, test = (forecast["splits"][k] for k in ("training", "calibration", "evaluation"))
    for info in (fit, cal, test):
        split(info)
    require(cal["requested"] == list(CAL) and test["requested"] == list(TEST)
            and fit["latest_label_end"] < CAL[0] and cal["latest_label_end"] < TEST[0]
            and fit["n"] == 6686 and cal["n"] == 941 and cal["positives"] == 240
            and test["n"] == len(rows) == 1033 and test["positives"] == sum(r["outcome"] for r in rows) == 268
            and test["actual"] == [min(r["t0"] for r in rows), max(r["t0"] for r in rows)]
            and test["actual"] == ["2018-05-23", "2018-06-07"], "Historical split gate failed")
    require(len(forecast["folds"]) == len(FOLDS), "Development folds missing")
    for fold, expected in zip(forecast["folds"], FOLDS, strict=True):
        fields(fold, {"fit", "validation", "metrics"})
        split(fold["fit"])
        split(fold["validation"])
        require(fold["validation"]["requested"] == list(expected) and
                fold["fit"]["latest_label_end"] < expected[0], "Development split boundary failed")
        metric_map(fold["metrics"])
    require(sum(f["validation"]["n"] for f in forecast["folds"]) == 3158
            and sum(f["validation"]["positives"] for f in forecast["folds"]) == 755, "Development count gate failed")
    metric_map(forecast["dev_pooled"])
    metric_map(forecast["evaluation"])


def verify_replays(rows, forecast):
    require(len(rows) == 1033, "Required historical replay case count failed")
    fields(forecast["calibration"], {"B1", "B2"})
    for calibrator in forecast["calibration"].values():
        fields(calibrator, {"slope", "intercept"})
        require(finite(calibrator["slope"]) and calibrator["slope"] > 0 and finite(calibrator["intercept"]),
                "Invalid calibration sigmoid")
    a, b = (forecast["calibration"]["B2"][k] for k in ("slope", "intercept"))
    for index, row in enumerate(rows, 1):
        require(row["case_id"] == f"R{index:04d}" and row["category"] in forecast["category_support"]
                and 1 <= row["observed_days"] <= 8 and row["outcome"] == int(row["observed_days"] >= 3)
                and all(probability(row[field]) for field in PROBABILITIES.values()), "Invalid replay record")
        logit = row["calibrated_logit"]
        require(close(a*row["margin"]+b, logit, 1e-8)
                and close(row["reference_logit"]+sum(row[name] for name in CONTRIBUTIONS), logit, 1e-8)
                and close(float(expit(logit)), row["probability"]), "Replay explanation or probability parity failed")
    require([r["t0"] for r in rows] == sorted(r["t0"] for r in rows), "Replay dates out of order")
    verify_splits(forecast, rows)
    metrics = public_metrics(rows)
    check_json_parity(forecast["evaluation"], metrics, "Exported metrics disagree")
    require(abs(metrics["B2"]["ap"] - .591) <= .005, "B2 retrospective average-precision gate failed")
    y, p = [r["outcome"] for r in rows], [r["probability"] for r in rows]
    check_json_parity(forecast["reliability"], reliability(y, p), "Overall reliability mismatch")
    ranked = sorted(rows, key=lambda r: -r["probability"])[:math.ceil(.1*len(rows))]
    require(close(forecast["ap_gain"], metrics["B2"]["ap"]-metrics["B1"]["ap"])
            and close(forecast["test_positive_rate"], sum(y)/len(y))
            and close(forecast["top_decile_precision"], sum(r["outcome"] for r in ranked)/len(ranked))
            and natural(forecast["test_channels"]) and 0 < forecast["test_channels"] <= len(rows)
            and finite(forecast["explanation_max_error"]) and 0 <= forecast["explanation_max_error"] <= 1e-8,
            "Invalid benchmark summary")
    low, high = forecast["bootstrap_interval"]
    require(finite(low) and finite(high) and -1 <= low <= high <= 1, "Invalid bootstrap interval")
    for category, info in forecast["category_support"].items():
        require(isinstance(category, str) and bool(category.strip()), "Invalid category")
        fields(info, CATEGORY_FIELDS | ({"reliability"} if info["supported"] else set()))
        for split in CATEGORY_FIELDS - {"supported"}:
            values = info[split]
            fields(values, {"n", "positives", "negatives"})
            require(all(natural(v) for v in values.values()) and values["n"] == values["positives"]+values["negatives"],
                    "Invalid category support counts")
        observed = [r for r in rows if r["category"] == category]
        total, positive = len(observed), sum(r["outcome"] for r in observed)
        check_json_parity(info["evaluation"], {"n": total, "positives": positive, "negatives": total-positive},
                          "Category support does not reconcile to replay rows")
        supported = all(info[s]["n"] >= 100 and min(info[s]["positives"], info[s]["negatives"]) >= 20
                        for s in ("calibration", "evaluation"))
        require(info["supported"] is supported, "Incorrect category support flag")
        if supported:
            bins = reliability([r["outcome"] for r in observed], [r["probability"] for r in observed])
            check_json_parity(info["reliability"], bins, "Category reliability mismatch")
    for split, counts in forecast["splits"].items():
        for key in ("n", "positives"):
            require(sum(c[split][key] for c in forecast["category_support"].values()) == counts[key],
                    "Category support does not reconcile to split")


def validate(directory, *, expected_id=None, check_runtime=True):
    try:
        require(directory.is_dir() and not directory.is_symlink(), "Release directory unavailable")
        require({p.name for p in directory.iterdir()} == ARTIFACTS | {"manifest.json"},
                "Release has missing or unexpected public files")
        require(all(p.is_file() and not p.is_symlink() for p in directory.iterdir()), "Invalid public file path")
        manifest = read_json(directory / "manifest.json")
        fields(manifest, MANIFEST_FIELDS | {"release_id", "built_at"})
        semantic = {key: manifest[key] for key in MANIFEST_FIELDS}
        identity = manifest["release_id"]
        require(type(manifest["schema_version"]) is int and manifest["schema_version"] == VERSION
                and identity == fingerprint(semantic)
                and (expected_id is None or identity == expected_id), "Release schema or manifest identity mismatch")
        require(manifest["source"] == SOURCE and HEX.fullmatch(manifest["taxonomy_id"])
                and manifest["configuration_hash"] == fingerprint(manifest["configuration"]),
                "Pinned source, taxonomy or configuration mismatch")
        fields(manifest["configuration"], {"train", "calibration", "evaluation", "development", "days_floor",
                                           "radar_from", "seed", "review_hash", "experiment"})
        config = manifest["configuration"]
        require(config["calibration"] == list(CAL) and config["evaluation"] == list(TEST)
                and config["development"] == [list(f) for f in FOLDS] and config["train"] == "label_end < 2018-04-23"
                and config["seed"] == 42 and config["days_floor"] == 100
                and config["radar_from"] == ANCHOR and HEX.fullmatch(config["review_hash"]),
                "Unexpected build configuration")
        if check_runtime:
            require(manifest["dependency_lock_hash"] == digest(ROOT / "requirements.txt")
                    and manifest["code_hash"] == code_hash(), "Release requires matching app code and dependency lock")
        fields(manifest["runtime"], {"python", "numerical_lock"})
        require(manifest["runtime"]["python"].startswith("3.12.")
                and HEX.fullmatch(manifest["runtime"]["numerical_lock"]), "Unsupported build runtime")
        require((manifest["build_revision"] is None
                 or re.fullmatch(r"[a-f0-9]{40}", manifest["build_revision"]))
                and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", manifest["built_at"]),
                "Invalid build revision or time")
        fields(manifest["artifacts"], ARTIFACTS)
        for name, metadata in manifest["artifacts"].items():
            fields(metadata, {"hash", "size", "rows"})
            path = directory / name
            require(natural(metadata["rows"]) and natural(metadata["size"]) and 0 < metadata["size"] <= 5_000_000
                    and metadata["size"] == path.stat().st_size and metadata["hash"] == digest(path),
                    f"Artifact checksum or size mismatch: {name}")
        for path in directory.iterdir():
            require(not CREDENTIAL.search(path.read_text(encoding="utf-8")), "Prohibited public credential pattern")
        csv_rows = {name: read_rows(directory / name) for name in SCHEMAS}
        for name, rows in csv_rows.items():
            require(len(rows) == manifest["artifacts"][name]["rows"], f"Manifest row count mismatch: {name}")
        evidence = read_json(directory / "evidence.json")
        fields(evidence, {"source", "taxonomy_id", "audit", "forecast", "radar", "sensitivity"})
        require(manifest["artifacts"]["evidence.json"]["rows"] == 1 and evidence["source"] == SOURCE
                and evidence["taxonomy_id"] == manifest["taxonomy_id"], "Cross-file identity mismatch")
        fields(evidence["audit"], AUDIT_FIELDS)
        require(evidence["audit"]["eligible_videos"] == 8802, "Pinned eligible cohort gate failed")
        fields(evidence["audit"]["invalid_ids"], {"#NAME?", "#VALUE!"})
        forecast = evidence["forecast"]
        fields(forecast, {"folds", "dev_pooled", "splits", "evaluation", "test_channels", "test_positive_rate",
                          "calibration", "top_decile_precision", "ap_gain", "bootstrap_interval",
                          "reliability", "category_support", "explanation_max_error"})
        sensitivity = evidence["sensitivity"]
        fields(sensitivity, {"eligible", "evaluation", "b1_ap", "b2_ap"})
        require(natural(sensitivity["eligible"]) and natural(sensitivity["evaluation"])
                and 0 < sensitivity["evaluation"] <= sensitivity["eligible"]
                and all(probability(sensitivity[k]) for k in ("b1_ap", "b2_ap")), "Invalid sensitivity metrics")
        radar = evidence["radar"]
        fields(radar, {"fit_before", "fit_rows", "observed_after", "assigned_after", "fit_similarity_floor",
                       "reviewed_assignments_after", "reviewed_topics", "reviews", "weeks_with_rising_cards",
                       "latest_example", "review_version", "reviewer", "review_date"})
        require(radar["fit_before"] == ANCHOR and is_date(radar["review_date"]) and
                all(isinstance(radar[k], str) and radar[k].strip() for k in ("review_version", "reviewer"))
                and natural(radar["fit_rows"]) and probability(radar["fit_similarity_floor"])
                and all(natural(radar[k]) for k in ("reviewed_assignments_after", "assigned_after", "observed_after"))
                and radar["reviewed_assignments_after"] <= radar["assigned_after"] <= radar["observed_after"],
                "Invalid Radar evidence")
        coverage, weeks, rows = (csv_rows[name] for name in ("coverage.csv", "topic_week.csv", "replays.csv"))
        dates = verify_coverage(coverage, evidence["audit"])
        verify_weeks(weeks, dates, manifest, radar)
        verify_replays(rows, forecast)
        scorer = read_json(directory / "scorer.json")
        fields(scorer, {"reference_logit", "numeric", "categories"})
        fields(scorer["numeric"], set(FEATURES) - {"category"})
        fields(scorer["categories"], set(forecast["category_support"]))
        require(manifest["artifacts"]["scorer.json"]["rows"] == 1
                and finite(scorer["reference_logit"])
                and close(scorer["reference_logit"], rows[0]["reference_logit"])
                and all(isinstance(term, list) and len(term) == 2 and all(map(finite, term))
                        for term in scorer["numeric"].values())
                and all(map(finite, scorer["categories"].values()))
                and all(close(scorer["categories"][r["category"]], r["category_contribution"])
                        for r in rows), "Invalid scenario scorer")
    except ReleaseValidationError:
        raise
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError, csv.Error) as error:
        raise ReleaseValidationError("Malformed or unavailable release artifacts") from error
    return Release(manifest, coverage, weeks, rows, evidence, scorer)


def get_current(output):
    try:
        pointer = read_json(output / "current.json")
        fields(pointer, {"release_id"})
        identity = pointer["release_id"]
        require(bool(HEX.fullmatch(identity)), "Invalid release pointer")
        return validate(output / "releases" / identity, expected_id=identity)
    except (OSError, TypeError, ValueError) as error:
        if isinstance(error, ReleaseValidationError):
            raise
        raise ReleaseValidationError("Active release pointer unavailable") from error
