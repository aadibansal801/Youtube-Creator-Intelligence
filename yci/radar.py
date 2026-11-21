"""Freeze past-only text clusters, bind reviewed labels, and export complete weeks."""
from dataclasses import dataclass
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .data import Dataset, load_verified_dataset
from .io import fingerprint, read_json, write_json
from .source import HASHES

ANCHOR = "2018-02-05"
SEED = 42
CLUSTERS = 36
INDIC_FILLERS = frozenset(("का", "के", "की", "में", "से", "है", "और", "को", "यह", "पर",
                          "hai", "ka", "ki", "ke", "se", "mein", "aur"))
STOP_WORDS = sorted(ENGLISH_STOP_WORDS | INDIC_FILLERS)
NUMERICAL = ("numpy", "pandas", "scikit-learn", "scipy", "threadpoolctl", "tzdata")
ROOT = Path(__file__).resolve().parents[1]
REASONS = ("incomplete_week", "empty_denominator", "insufficient_comparison_weeks",
           "aggregate_group", "below_support", "concentrated", "nonpositive_momentum", "eligible")


class TaxonomyReviewError(ValueError):
    pass


@dataclass
class RadarResult:
    taxonomy_id: str
    taxonomy: dict
    assignments: pd.DataFrame
    weeks: list[dict]
    review: dict
    evidence: dict


def clean_title(value):
    folded = unicodedata.normalize("NFC", value).casefold()
    return " ".join("".join(ch if unicodedata.category(ch)[0] in "LMN" else " "
                            for ch in folded).split())


def array_hash(array):
    import hashlib

    array = np.ascontiguousarray(array)
    content = hashlib.sha256(array.tobytes()).hexdigest()
    return fingerprint({"dtype": array.dtype.str, "shape": list(array.shape), "bytes": content})


def numerical_lock():
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    return sorted(line for line in lines if line.partition("==")[0] in NUMERICAL)


@threadpool_limits.wrap(limits=1)
def fit_taxonomy(data: Dataset):
    first, calendar = data.first, data.calendar
    usable = calendar.status.eq("usable")
    raw = first.loc[(first.t0 > calendar.index[0]) & ~first.video_error_or_removed
                    & first.t0.map(usable)].copy()
    raw["text"] = raw.title.map(clean_title)
    train = raw.t0.lt(ANCHOR)
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=4,
                            max_features=32000, sublinear_tf=True)
    words = TfidfVectorizer(tokenizer=str.split, token_pattern=None, stop_words=STOP_WORDS,
                            ngram_range=(1, 2), min_df=5, max_df=.28,
                            max_features=18000, sublinear_tf=True)
    text = raw.loc[train, "text"]
    fitting = normalize(hstack((chars.fit_transform(text)*.65, words.fit_transform(text)*.35),
                               format="csr"))
    model = MiniBatchKMeans(n_clusters=CLUSTERS, n_init=10, random_state=SEED,
                           batch_size=512).fit(fitting)
    all_matrix = normalize(hstack((chars.transform(raw.text)*.65, words.transform(raw.text)*.35),
                                  format="csr"))
    centers = normalize(model.cluster_centers_)
    sims = all_matrix @ centers.T
    raw["topic"] = sims.argmax(axis=1)
    raw["similarity"] = sims.max(axis=1)
    threshold = float(np.quantile(raw.loc[train, "similarity"], .10))
    raw.loc[raw.similarity.lt(threshold), "topic"] = -1
    raw["week"] = raw.t0 - pd.to_timedelta(raw.t0.dt.dayofweek, unit="D")
    manifest = {
        "source_hashes": HASHES, "training_id_hash": fingerprint(raw.loc[train, "video_id"].tolist()),
        "normalization_hash": fingerprint(["NFC", "casefold", "LMN", "collapse-space",
                                          unicodedata.unidata_version, STOP_WORDS]),
        "blocks": [{"vocabulary": fingerprint(vec.get_feature_names_out().tolist()),
                    "idf": array_hash(vec.idf_)} for vec in (chars, words)],
        "centroids": array_hash(centers), "threshold": threshold, "seed": SEED,
        "numeric_lock": fingerprint(numerical_lock()), "fit_before": ANCHOR,
        "configuration": {"clusters": CLUSTERS, "n_init": 10, "batch_size": 512,
                          "char": ["char_wb", [3, 5], 4, 32000, .65],
                          "word": [[1, 2], 5, .28, 18000, .35], "sublinear_tf": True},
    }
    return fingerprint(manifest), manifest, raw


def review_samples(raw):
    ordered = raw.loc[raw.t0.ge(ANCHOR) & raw.topic.ge(0)].sort_values(
        ["similarity", "t0", "video_id"])
    rng = np.random.default_rng(SEED)
    samples = {}
    for cluster, group in ordered.groupby("topic"):
        low = group.head(5)
        rest = group.iloc[5:].sort_values(["t0", "video_id"])
        buckets = np.array_split(np.arange(len(rest)), min(15, len(rest))) if len(rest) else []
        sample = pd.concat([low, rest.iloc[[rng.choice(bucket) for bucket in buckets]]])
        samples[int(cluster)] = [
            {"source_id": row.video_id, "date": row.t0.date().isoformat(), "title": row.title,
             "similarity": float(row.similarity), "stratum": "low similarity" if i < len(low) else "date sample"}
            for i, row in enumerate(sample.itertuples(index=False))
        ]
    return samples


def sample_hash(examples):
    return fingerprint([row["source_id"] for row in examples])


def bind_labels(path, taxonomy_id, samples):
    try:
        config = read_json(path)
        if (set(config) != {"taxonomy_id", "version", "reviewer", "date", "groups"}
                or config["taxonomy_id"] != taxonomy_id):
            raise TaxonomyReviewError("Label mapping taxonomy fingerprint mismatch")
        if any(not isinstance(config[field], str) or not config[field].strip()
               for field in ("version", "reviewer", "date")):
            raise TaxonomyReviewError("Missing review identity")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", config["date"]):
            raise TaxonomyReviewError("Invalid review date")
        groups = config["groups"]
        if set(groups) != {str(i) for i in range(CLUSTERS)}:
            raise TaxonomyReviewError("Each cluster needs exactly one review disposition")
        published, records, summary = {}, {}, []
        for key, group in groups.items():
            cluster = int(key)
            if (not isinstance(group.get("reason"), str) or not group["reason"].strip()):
                raise TaxonomyReviewError("Missing cluster disposition reason")
            if set(group) == {"reason"}:
                continue
            if set(group) != {"name", "reason", "judgments", "sample_hash", "series", "publish"}:
                raise TaxonomyReviewError("Unknown or missing cluster review field")
            examples = samples.get(cluster, [])
            marks = group["judgments"]
            if (not isinstance(group["name"], str) or not group["name"].strip()
                    or type(group["series"]) is not bool or type(group["publish"]) is not bool
                    or not isinstance(marks, str) or set(marks) - {"0", "1", "?"}
                    or len(marks) != len(examples) or group["sample_hash"] != sample_hash(examples)):
                raise TaxonomyReviewError("Invalid label or review sample binding")
            relevant = marks.count("1")
            if group["publish"]:
                if ("?" in marks or len(marks) < 10 or relevant / len(marks) < .8
                        or group["name"] in published.values()
                        or group["name"] in ("Other topics", "Unassigned")):
                    raise TaxonomyReviewError("Published group fails review quality or name uniqueness")
                published[cluster] = group["name"]
                summary.append({"cluster": cluster, "label": group["name"], "series": group["series"],
                                "sample": len(marks), "relevant": relevant})
            records[key] = {**group, "examples": [
                {**row, "judgment": mark} for row, mark in zip(examples, marks, strict=True)
            ]}
    except TaxonomyReviewError:
        raise
    except (OSError, ValueError, TypeError, AttributeError, KeyError) as error:
        raise TaxonomyReviewError("Invalid topic configuration") from error
    return published, {**config, "groups": {**groups, **records}}, summary


def weekly_grid(raw, calendar, taxonomy_id, labels):
    names = {**labels, -2: "Other topics", -1: "Unassigned"}
    public_ids = {key: f"{taxonomy_id}:{key if key >= 0 else ('other' if key == -2 else 'unassigned')}"
                  for key in names}
    usable = calendar.status.eq("usable")
    observed = calendar.source_present
    mondays = pd.date_range(calendar.index.min(), calendar.index.max(), freq="W-MON")
    periods = {week: pd.date_range(week, periods=7) for week in mondays}
    full = [week for week, dates in periods.items() if usable.reindex(dates, fill_value=False).all()]
    raw = raw.assign(group=raw.topic.where(raw.topic.isin([*labels, -1]), -2))
    totals = raw.groupby("week").size()
    counts = raw.groupby(["week", "group"]).size()
    by_group = raw.groupby(["week", "group"]).channel_title.value_counts()
    grid = []
    for week, dates in periods.items():
        if week < pd.Timestamp(ANCHOR):
            continue
        complete = week in full
        comparisons = [p for p in full if week - pd.Timedelta(weeks=6) <= p < week][-4:] if complete else []
        history = int(totals.reindex(comparisons, fill_value=0).sum())
        enough = len(comparisons) == 4 and history > 0
        denominator = int(totals.get(week, 0)) if complete else None
        for group, label in names.items():
            n = int(counts.get((week, group), 0)) if complete else None
            channels = by_group.get((week, group), pd.Series(dtype=int))
            breadth = len(channels) if complete else None
            top = float(channels.max() / n) if n else None
            prior = sum(int(counts.get((p, group), 0)) for p in comparisons) / history if enough else None
            expected = denominator * prior if enough else None
            momentum = float(np.log((n + 2)/(expected + 2))) if expected is not None and denominator else None
            if not complete:
                reason = REASONS[0]
            elif not denominator:
                reason = REASONS[1]
            elif not enough:
                reason = REASONS[2]
            elif group < 0:
                reason = REASONS[3]
            elif n < 5 or breadth < 3:
                reason = REASONS[4]
            elif top > .50:
                reason = REASONS[5]
            elif momentum <= 0:
                reason = REASONS[6]
            else:
                reason = REASONS[7]
            grid.append(dict(week_start=week.date().isoformat(), topic_id=public_ids[group], label=label,
                             count=n, denominator=denominator, expected=expected, prior_share=prior,
                             share=n / denominator if denominator else None, contributors=breadth,
                             largest_share=top, momentum=momentum, reason=reason,
                             observed_days=int(observed.reindex(dates, fill_value=False).sum()),
                             usable_days=int(usable.reindex(dates, fill_value=False).sum()),
                             comparison_weeks="|".join(p.date().isoformat() for p in comparisons)))
    return sorted(grid, key=lambda row: (row["week_start"], row["topic_id"]))


def build_radar(data, config_path) -> RadarResult:
    taxonomy_id, identity, raw = fit_taxonomy(data)
    labels, review, summary = bind_labels(config_path, taxonomy_id, review_samples(raw))
    grid = weekly_grid(raw, data.calendar, taxonomy_id, labels)
    post = raw.loc[raw.t0.ge(ANCHOR)]
    scored = [r for r in grid if r["reason"] == "eligible"]
    evidence = dict(fit_before=ANCHOR, fit_rows=len(raw)-len(post), observed_after=len(post),
                    assigned_after=int(post.topic.ge(0).sum()), fit_similarity_floor=identity["threshold"],
                    reviewed_assignments_after=int(post.topic.isin(labels).sum()),
                    reviewed_topics=len(labels), reviews=summary,
                    weeks_with_rising_cards=len({r["week_start"] for r in scored}),
                    latest_example=max((r["week_start"] for r in scored), default=None))
    return RadarResult(taxonomy_id, identity, raw, grid, review, evidence)


def main():
    """Produce private samples for an explicit, prepublication review."""
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("review_output", type=Path)
    args = parser.parse_args()
    data = load_verified_dataset(args.data_dir)
    taxonomy_id, manifest, assignments = fit_taxonomy(data)
    samples = review_samples(assignments)
    write_json(args.review_output, {"taxonomy_id": taxonomy_id, "manifest": manifest,
                                    "samples": {str(k): {"hash": sample_hash(v), "examples": v}
                                                for k, v in samples.items()}})
    print(taxonomy_id)


if __name__ == "__main__":
    main()
