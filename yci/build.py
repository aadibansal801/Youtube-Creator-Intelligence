"""Offline build, validation and atomic activation for India Trending Replay."""
import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
import platform
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import perf_counter
import traceback
from uuid import uuid4

from filelock import FileLock

from .data import DAY_FLOOR, load_verified_dataset
from .forecast import CAL, FOLDS, TEST, ForecastGateError, build_forecast, public_metrics
from .io import atomic_json, digest, fingerprint, write_json
from .radar import ANCHOR, SEED, build_radar, numerical_lock
from .release import ROOT, SCHEMAS, VERSION, code_hash, read_rows, require, validate
from .source import SOURCE


def log(**event):
    print(json.dumps(event, ensure_ascii=True), flush=True)


@contextmanager
def stage(name, run_id, **info):
    started = perf_counter()
    try:
        yield info
    except Exception as error:
        log(stage=name, run_id=run_id, status="failed", error=type(error).__name__,
            duration_seconds=round(perf_counter()-started, 3))
        raise
    else:
        log(stage=name, run_id=run_id, status="ok",
            duration_seconds=round(perf_counter()-started, 3), **info)


def git_revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_rows(directory, name, rows):
    with (directory / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SCHEMAS[name]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def archive_scan(directory, data):
    known = set(data.clean.video_id)
    for path in directory.iterdir():
        tokens = set(re.findall(r"(?<![A-Za-z0-9_-])[A-Za-z0-9_-]{11}(?![A-Za-z0-9_-])",
                                path.read_text(encoding="utf-8")))
        require(not known.intersection(tokens), "Source video identifier detected in public artifact")


def activate(output, release_id):
    """Activate a previously validated bundle after restoring its matching code and lock."""
    require(bool(re.fullmatch(r"[a-f0-9]{64}", release_id)), "Invalid rollback release ID")
    with FileLock(output / ".build.lock", timeout=0):
        validate(output / "releases" / release_id, expected_id=release_id)
        atomic_json(output / "current.json", {"release_id": release_id})


def build(data_dir, output, config_path, private):
    run_id = uuid4().hex
    output.mkdir(parents=True, exist_ok=True)
    staging = output / ".staging" / run_id
    with FileLock(output / ".build.lock", timeout=0):
        try:
            with stage("source_validation", run_id) as info:
                if sys.version_info[:2] != (3, 12):
                    raise ForecastGateError("Build requires Python 3.12")
                lock = numerical_lock()
                for line in lock:
                    name, pin = line.split("==")
                    if version(name) != pin:
                        raise ForecastGateError(f"Numerical dependency does not match lock: {name}")
                if len(lock) != 6:
                    raise ForecastGateError("Incomplete numerical lock")
                inputs = {"build_revision": git_revision(), "code_hash": code_hash(),
                          "dependency_lock_hash": digest(ROOT / "requirements.txt")}
                data = load_verified_dataset(data_dir)
                info.update(rows=data.audit["rows"], valid_video_dates=len(data.clean))
            with stage("preparation", run_id) as info:
                info.update(first_observed=len(data.first), calendar_dates=len(data.calendar))
                coverage = [{"date": t.date().isoformat(), "valid_rows": int(r.valid_rows),
                             "status": r.status} for t, r in data.calendar.iterrows()]
                config = {"train": "label_end < 2018-04-23", "calibration": CAL, "evaluation": TEST,
                          "development": FOLDS, "days_floor": DAY_FLOOR, "radar_from": ANCHOR,
                          "seed": SEED, "review_hash": digest(config_path), "experiment": "retrospective-r2"}
            with stage("forecast", run_id) as info:
                forecast = build_forecast(data)
                gap = build_forecast(data, gap_only=True).evidence
                sensitivity = dict(eligible=gap["audit"]["eligible_videos"], evaluation=gap["splits"]["evaluation"]["n"],
                                   b1_ap=gap["evaluation"]["B1"]["ap"], b2_ap=gap["evaluation"]["B2"]["ap"])
                audit = forecast.evidence.pop("audit")
                info.update(eligible=audit["eligible_videos"], evaluation=len(forecast.predictions),
                            b2_ap=forecast.evidence["evaluation"]["B2"]["ap"])
                if (info["eligible"] != 8802 or info["evaluation"] != 1033
                        or abs(info["b2_ap"]-.591) > .005):
                    raise ForecastGateError("Pinned benchmark count or AP gate failed")
            with stage("radar", run_id) as info:
                radar = build_radar(data, config_path)
                info.update(taxonomy_id=radar.taxonomy_id, published_topics=radar.evidence["reviewed_topics"],
                            weeks_with_cards=radar.evidence["weeks_with_rising_cards"])
            with stage("export", run_id) as info:
                staging.mkdir(parents=True)
                rows_by_name = {"coverage.csv": coverage, "topic_week.csv": radar.weeks,
                                "replays.csv": forecast.predictions}
                for name, rows in rows_by_name.items():
                    write_rows(staging, name, rows)
                write_json(staging / "scorer.json", forecast.scorer)
                forecast.evidence["evaluation"] = public_metrics(read_rows(staging / "replays.csv"))
                write_json(staging / "evidence.json",
                           {"source": SOURCE, "taxonomy_id": radar.taxonomy_id, "audit": {**data.audit, **audit},
                            "forecast": forecast.evidence, "sensitivity": sensitivity,
                            "radar": {**radar.evidence, "review_version": radar.review["version"],
                                      "reviewer": radar.review["reviewer"], "review_date": radar.review["date"]}})
                metadata = {path.name: {"rows": len(rows_by_name.get(path.name, [1])),
                                        "hash": digest(path), "size": path.stat().st_size} for path in staging.iterdir()}
                manifest = {"schema_version": VERSION, "source": SOURCE, "configuration": config,
                            "configuration_hash": fingerprint(config), "taxonomy_id": radar.taxonomy_id,
                            **inputs, "runtime": {"python": platform.python_version(),
                                                  "numerical_lock": fingerprint(lock)}, "artifacts": metadata}
                release_id = fingerprint(manifest)
                write_json(staging / "manifest.json", {**manifest, "release_id": release_id,
                           "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
                info.update(release_id=release_id, artifact_bytes=sum(m["size"] for m in metadata.values()))
            with stage("release_validation", run_id, release_id=release_id):
                archive_scan(staging, data)
                validate(staging, expected_id=release_id)
                require(config["review_hash"] == digest(config_path), "Topic review changed during build")
            with stage("activation", run_id, release_id=release_id):
                destination = output / "releases" / release_id
                destination.parent.mkdir(exist_ok=True)
                internal = private / release_id
                internal.mkdir(parents=True, exist_ok=True)
                atomic_json(internal / "review.json", {"taxonomy": radar.taxonomy, **radar.review})
                atomic_json(internal / "membership.json", forecast.membership)
                if destination.exists():
                    validate(destination, expected_id=release_id)
                else:
                    staging.rename(destination)
                atomic_json(output / "current.json", {"release_id": release_id})
            return release_id
        finally:
            if staging.exists():
                shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--review", type=Path, default=ROOT / "configs/topics_reviewed.json")
    parser.add_argument("--private", type=Path, default=ROOT / ".scratch/build")
    parser.add_argument("--activate", metavar="RELEASE_ID", help="Validate and reactivate a complete bundle")
    args = parser.parse_args()
    try:
        if args.activate:
            activate(args.output, args.activate)
            log(stage="rollback_activation", status="ok", release_id=args.activate)
        else:
            build(args.data_dir, args.output, args.review, args.private)
    except Exception as error:
        log(stage="command", status="failed", error=type(error).__name__)
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
