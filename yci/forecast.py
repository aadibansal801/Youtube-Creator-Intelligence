"""As-of features, purged splits, calibration and replay materialization."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .data import Dataset, load_verified_dataset
from .io import fingerprint

FOLDS = (("2018-02-05", "2018-02-25"), ("2018-02-26", "2018-03-18"),
         ("2018-03-19", "2018-04-15"))
CAL = ("2018-04-23", "2018-05-06")
TEST = ("2018-05-14", "2018-06-07")
AGE = ["log_views", "log_age"]
EXTRA = ["log_like_ratio", "log_comment_ratio", "log_channel_entries_28d",
         "comments_disabled", "ratings_disabled"]
FEATURES = [*AGE, *EXTRA, "category"]
CONTRIBUTIONS = ["category_contribution", "views_age_contribution",
                 "engagement_contribution", "channel_history_contribution"]
PROBABILITIES = {"Constant": "constant_probability", "B0": "category_probability",
                 "B1": "b1_probability", "B2": "probability"}


class ForecastGateError(ValueError):
    pass


@dataclass
class ForecastResult:
    pipeline: Pipeline
    calibrator: LogisticRegression
    membership: dict
    training_reference: np.ndarray
    evaluation_features: pd.DataFrame
    observed: pd.DataFrame
    predictions: list[dict]
    evidence: dict
    scorer: dict


def first_appearance_features(views, age_days, likes, comments, channel_entries,
                              comments_disabled, ratings_disabled):
    view_floor = np.maximum(views, 1)
    return {
        "log_views": np.log1p(views),
        "log_age": np.log1p(age_days),
        "log_like_ratio": np.log1p(1000 * np.where(ratings_disabled, 0, likes) / view_floor),
        "log_comment_ratio": np.log1p(1000 * np.where(comments_disabled, 0, comments) / view_floor),
        "log_channel_entries_28d": np.log1p(channel_entries),
        "comments_disabled": comments_disabled,
        "ratings_disabled": ratings_disabled,
    }


def score_features(scorer, features):
    terms = {name: float((features[name] - center) * weight)
             for name, (center, weight) in scorer["numeric"].items()}
    factors = {
        "category_contribution": scorer["categories"][features["category"]],
        "views_age_contribution": sum(terms[name] for name in AGE),
        "engagement_contribution": sum(terms[name] for name in (
            "log_like_ratio", "log_comment_ratio", "comments_disabled", "ratings_disabled")),
        "channel_history_contribution": terms["log_channel_entries_28d"],
    }
    return scorer["reference_logit"] + sum(factors.values()), factors


def prepare_forecast(data: Dataset, gap_only=False):
    first = data.first.set_index("video_id")
    dates = data.calendar.index
    excluded = data.calendar.status.eq("missing") if gap_only else ~data.calendar.status.eq("usable")
    unusable = dates[excluded]
    clock = (first.t0 - dates[0]).dt.days.to_numpy()
    gaps = (unusable - dates[0]).days.to_numpy()
    lost = gaps.searchsorted(clock) - gaps.searchsorted(clock - 28)
    available = 28 - lost
    entries = np.zeros(len(first), dtype=int)
    for positions in first.groupby("channel_title").indices.values():
        days = clock[positions]
        assert np.all(days[:-1] <= days[1:])
        ref = days[~np.isin(days, gaps)]
        entries[positions] = ref.searchsorted(days) - ref.searchsorted(days - 28)
    feature = pd.DataFrame(first_appearance_features(
        first.views, first.age_days, first.likes, first.comment_count,
        entries * 28 / available.clip(min=1), first.comments_disabled, first.ratings_disabled),
        index=first.index)
    feature["category"] = first.category
    labels = first[["t0", "channel_title"]].copy()
    labels["label_end"] = labels.t0 + pd.Timedelta(days=7)
    snapshots = data.clean[["video_id", "date"]].join(labels[["t0", "label_end"]], on="video_id")
    observed = snapshots.loc[snapshots.date.le(snapshots.label_end)].groupby("video_id").date.agg(["size", "max"])
    labels["observed_days"] = observed["size"]
    labels["reentry"] = (observed["max"] - labels.t0).dt.days + 1 > observed["size"]
    labels["outcome"] = labels.observed_days.ge(3).astype(int)
    warmup = clock < 28
    right = ~warmup & labels.label_end.gt(dates[-1])
    coverage = ~warmup & ~right & (gaps.searchsorted(clock + 7, side="right") > gaps.searchsorted(clock - 7))
    removed = ~warmup & ~right & ~coverage & first.video_error_or_removed
    eligible = ~(warmup | right | coverage | removed)
    audit = {"warmup_excluded": int(warmup.sum()), "right_censored_after_warmup": int(right.sum()),
             "gap_excluded_after_warmup_and_right": int(coverage.sum()),
             "removed_excluded_after_other_filters": int(removed.sum()), "eligible_videos": int(eligible.sum()),
             "eligible_positives": int(labels.loc[eligible, "outcome"].sum()),
             "eligible_rows_with_incomplete_channel_lookback": int((eligible & (lost > 0)).sum())}
    return feature.loc[eligible, FEATURES], labels.loc[eligible], audit


def metric(y, p):
    return {"ap": float(average_precision_score(y, p)), "brier": float(brier_score_loss(y, p)),
            "roc_auc": float(roc_auc_score(y, p)), "log_loss": float(log_loss(y, p, labels=[0, 1]))}


def train(features, y, numeric):
    transform = ColumnTransformer([("numeric", StandardScaler(), numeric),
                                   ("category", OneHotEncoder(handle_unknown="ignore"), ["category"])])
    return make_pipeline(transform, LogisticRegression(C=1, max_iter=1000, random_state=42)).fit(
        features[[*numeric, "category"]], y)


def prior(features, fit, test):
    by_category = fit.outcome.groupby(features.loc[fit.index, "category"]).agg(["sum", "count"])
    prevalence = fit.outcome.mean()
    smoothed = (by_category["sum"] + 20*prevalence) / (by_category["count"] + 20)
    return features.loc[test.index, "category"].map(smoothed).fillna(prevalence).to_numpy()


def fit_models(features, fit):
    return {name: train(features.loc[fit.index], fit.outcome, numeric)
            for name, numeric in (("B1", AGE), ("B2", [*AGE, *EXTRA]))}


def model_input(features, name):
    return features[[*AGE, *([] if name == "B1" else EXTRA), "category"]]


def sigmoid_coefficients(calibrator):
    a, b = float(calibrator.coef_[0, 0]), float(calibrator.intercept_[0])
    if not np.isfinite([a, b]).all() or a <= 0:
        raise ForecastGateError("Calibration sigmoid requires finite coefficients and positive slope")
    return a, b


def bootstrap(hold, baseline, candidate):
    rng = np.random.default_rng(42)
    groups = list(hold.reset_index(drop=True).groupby("channel_title").indices.values())
    y = hold.outcome.to_numpy()
    deltas = []
    for _ in range(1200):
        indices = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if y[indices].min() != y[indices].max():
            deltas.append(average_precision_score(y[indices], candidate[indices])
                          - average_precision_score(y[indices], baseline[indices]))
    return np.quantile(deltas, [.025, .975]).tolist()


def reliability(y, p):
    y, p = np.asarray(y), np.asarray(p)
    ordered = np.argsort(p, kind="stable")
    y, p = y[ordered], p[ordered]
    values, counts = np.unique(p, return_counts=True)
    ends = np.cumsum(counts)
    boundaries = [0, len(p)]
    for cut in np.arange(1, 5) * len(p) / 5:
        if len(values) > 1:
            boundaries.append(int(ends[:-1][np.argmin(np.abs(ends[:-1] - cut))]))
    boundaries = sorted(set(boundaries))
    bins = []
    z = 1.959963984540054
    for start, end in zip(boundaries, boundaries[1:]):
        n, pos = end-start, int(y[start:end].sum())
        observed = pos / n
        center = (observed + z*z/(2*n))/(1 + z*z/n)
        offset = z*np.sqrt(observed*(1-observed)/n + z*z/(4*n*n))/(1 + z*z/n)
        bins.append(dict(lower=float(p[start]), upper=float(p[end-1]), n=n, positives=pos,
                         mean_probability=float(p[start:end].mean()), observed_rate=observed,
                         wilson_low=max(0., float(center-offset)), wilson_high=min(1., float(center+offset))))
    return bins


def public_metrics(predictions):
    y = [row["outcome"] for row in predictions]
    return {model: metric(y, [row[field] for row in predictions])
            for model, field in PROBABILITIES.items()}


def select_window(labels, dates):
    return labels.loc[labels.t0.between(*dates)].sort_values(["t0", "video_id"])


def split_info(rows, requested):
    return dict(requested=list(requested), actual=[rows.t0.min().date().isoformat(),
                                                 rows.t0.max().date().isoformat()],
                latest_label_end=rows.label_end.max().date().isoformat(),
                n=len(rows), positives=int(rows.outcome.sum()), membership_hash=fingerprint(rows.index.tolist()))


@threadpool_limits.wrap(limits=1)
def build_forecast(data: Dataset, *, gap_only=False) -> ForecastResult:
    features, labels, audit = prepare_forecast(data, gap_only)
    development, membership, pooled, pooled_y = [], {}, {name: [] for name in PROBABILITIES}, []
    for index, dates in enumerate(FOLDS, 1):
        fit = labels.loc[labels.label_end.lt(dates[0])]
        validation = select_window(labels, dates)
        models = fit_models(features, fit)
        val = features.loc[validation.index]
        predictions = {name: model.predict_proba(model_input(val, name))[:, 1] for name, model in models.items()}
        predictions["B0"] = prior(features, fit, validation)
        predictions["Constant"] = np.full(len(val), fit.outcome.mean())
        details = {"fit": split_info(fit, [audit_date(data, 28), None]),
                   "validation": split_info(validation, dates),
                   "metrics": {name: metric(validation.outcome, p) for name, p in predictions.items()}}
        development.append(details)
        membership[f"fold_{index}"] = {"fit": fit.index.tolist(), "validation": validation.index.tolist()}
        pooled_y.extend(validation.outcome)
        for name, p in predictions.items():
            pooled[name].extend(p)
    # Freeze one no-skill score across the pooled development cases.
    pooled["Constant"] = np.full(len(pooled_y), pooled["Constant"][0])
    fit = labels.loc[labels.label_end.lt(CAL[0])]
    cal = select_window(labels, CAL)
    hold = select_window(labels, TEST)
    if not fit.label_end.lt(CAL[0]).all() or not cal.label_end.lt(TEST[0]).all():
        raise ForecastGateError("Split labels cross a scoring boundary")
    membership.update(fit=fit.index.tolist(), calibration=cal.index.tolist(), evaluation=hold.index.tolist())
    models = fit_models(features, fit)
    final = features.loc[hold.index]
    scores, margins, logits, calibrators = {}, {}, {}, {}
    for name, base in models.items():
        cal_margin = base.decision_function(model_input(features.loc[cal.index], name))
        calibrator = LogisticRegression(C=1000).fit(cal_margin.reshape(-1, 1), cal.outcome)
        a, b = sigmoid_coefficients(calibrator)
        margins[name] = base.decision_function(model_input(final, name))
        logits[name] = a*margins[name] + b
        scores[name] = expit(logits[name])
        calibrators[name] = calibrator
    b2, platt = models["B2"], calibrators["B2"]
    transform, estimator = b2.steps[0][1], b2.steps[1][1]
    reference = np.asarray(transform.transform(features.loc[fit.index]).mean(axis=0)).ravel()
    a, b = sigmoid_coefficients(platt)
    baseline_logit = float(a * (estimator.intercept_[0] + estimator.coef_[0] @ reference) + b)
    numeric = [*AGE, *EXTRA]
    n = len(numeric)
    weights = a * estimator.coef_[0]
    scaler = transform.named_transformers_["numeric"]
    centers = scaler.mean_ + scaler.scale_ * reference[:n]
    encoded = transform.named_transformers_["category"].categories_[0]
    category_weights = dict(zip(encoded, weights[n:], strict=True))
    category_reference = weights[n:] @ reference[n:]
    scorer = {
        "reference_logit": baseline_logit,
        "numeric": {name: [float(center), float(weight)] for name, center, weight in zip(
            numeric, centers, weights[:n] / scaler.scale_, strict=True)},
        "categories": {category: float(category_weights.get(category, 0) - category_reference)
                       for category in data.categories},
    }
    scored = [score_features(scorer, row) for row in final.to_dict("records")]
    parity = float(np.max(np.abs(np.array([logit for logit, _ in scored]) - logits["B2"])))
    if parity > 1e-8:
        raise ForecastGateError("Grouped explanation logit parity failed")
    b0 = prior(features, fit, hold)
    rows = []
    for index, row in enumerate(hold.itertuples(index=True)):
        rows.append({
            "case_id": f"R{index+1:04d}", "t0": row.t0.date().isoformat(),
            "category": final.loc[row.Index, "category"], "probability": float(scores["B2"][index]),
            "category_probability": float(b0[index]), "b1_probability": float(scores["B1"][index]),
            "constant_probability": float(fit.outcome.mean()),
            "observed_days": int(row.observed_days), "outcome": int(row.outcome),
            "margin": float(margins["B2"][index]), "calibrated_logit": float(logits["B2"][index]),
            "reference_logit": baseline_logit,
            **scored[index][1],
        })
    support = {}
    for category in data.categories:
        detail = {}
        for name, part in (("training", fit), ("calibration", cal), ("evaluation", hold)):
            selected = part.loc[features.loc[part.index, "category"].eq(category)]
            detail[name] = {"n": len(selected), "positives": int(selected.outcome.sum()),
                            "negatives": len(selected) - int(selected.outcome.sum())}
        supported = all(s["n"] >= 100 and min(s["positives"], s["negatives"]) >= 20
                        for s in (detail["calibration"], detail["evaluation"]))
        detail["supported"] = supported
        if supported:
            mask = final.category.eq(category)
            detail["reliability"] = reliability(hold.loc[mask, "outcome"], scores["B2"][mask])
        support[category] = detail
    evaluation = public_metrics(rows)
    evidence = {"audit": audit, "folds": development,
                "dev_pooled": {name: metric(pooled_y, combined) for name, combined in pooled.items()},
                "splits": {"training": split_info(fit, [audit_date(data, 28), None]),
                           "calibration": split_info(cal, CAL), "evaluation": split_info(hold, TEST)},
                "evaluation": evaluation, "test_channels": int(hold.channel_title.nunique()),
                "test_positive_rate": float(hold.outcome.mean()),
                "calibration": {name: dict(zip(["slope", "intercept"], sigmoid_coefficients(calibrator)))
                                for name, calibrator in calibrators.items()},
                "top_decile_precision": float(hold.iloc[np.argsort(-scores["B2"], kind="stable")
                                                       [:int(np.ceil(.1*len(hold)))]]["outcome"].mean()),
                "ap_gain": evaluation["B2"]["ap"] - evaluation["B1"]["ap"],
                "bootstrap_interval": bootstrap(hold, scores["B1"], scores["B2"]),
                "reliability": reliability(hold.outcome, scores["B2"]), "category_support": support,
                "explanation_max_error": parity}
    return ForecastResult(b2, platt, membership, reference, final, hold, rows, evidence, scorer)


def audit_date(data, offset):
    return (data.calendar.index[0] + pd.Timedelta(days=offset)).date().isoformat()


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--gap-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build_forecast(load_verified_dataset(args.data_dir),
                                   gap_only=args.gap_only).evidence, indent=2))


if __name__ == "__main__":
    main()
