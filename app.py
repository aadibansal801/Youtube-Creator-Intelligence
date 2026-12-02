"""Read-only historical India chart replay."""
from datetime import date, timedelta
import logging
from pathlib import Path

import plotly.graph_objects as go
from scipy.special import expit
import streamlit as st

from yci.forecast import CONTRIBUTIONS, first_appearance_features, score_features
from yci.release import ReleaseValidationError, get_current

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger("yci.serving")
ACCENT = "#047766"
PALE = "#9fb7bb"
MISSING = "#cbd5e1"
ORANGE = "#ba552f"
GROUPS = ["Category", "Views and upload age", "Engagement and settings", "Channel history"]
REASON_TEXT = {
    "incomplete_week": "Coverage is incomplete. Scoring requires seven usable days.",
    "empty_denominator": "No new chart entrants were observed in this complete week.",
    "insufficient_comparison_weeks": "A score needs four usable comparison weeks in the preceding six weeks.",
    "aggregate_group": "This group is shown in the history and remains in the share denominator.",
    "below_support": "Fewer than five entrants or three contributing channel names.",
    "concentrated": "One channel name contributed more than half of the group's entrants.",
    "nonpositive_momentum": "The group's smoothed observed-to-expected ratio did not increase.",
}


@st.cache_resource(show_spinner=False)
def pinned_release(root):
    LOG.info("serving startup")
    try:
        release = get_current(root)
    except ReleaseValidationError as error:
        LOG.error("readiness=false error=%s", type(error).__name__)
        return None
    LOG.info("validated release_id=%s", release.manifest["release_id"])
    return release


@st.cache_data(show_spinner=False)
def widget_index(release_id, _release):
    weeks = {}
    for row in _release.weeks:
        weeks.setdefault(row["week_start"], []).append(row)
    cases = {}
    for row in _release.replays:
        cases.setdefault(row["category"], []).append(row)
    return weeks, cases


@st.cache_resource(show_spinner=False)
def log_readiness(release_id):
    LOG.info("readiness=true release_id=%s", release_id)
    return True


def date_label(value):
    chosen = date.fromisoformat(value)
    return chosen.strftime("%d %b %Y").lstrip("0")


def week_label(value):
    start = date.fromisoformat(value)
    return f"{start.day} {start:%b} – {date_label((start+timedelta(days=6)).isoformat())}"


def percent(value):
    return "—" if value is None else f"{value:.1%}"


def plot(figure, *, alt, key, height=300):
    figure.update_layout(height=height, margin=dict(l=8, r=8, b=10, t=15),
                         legend=dict(orientation="h", x=0, y=1.1))
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False, "responsive": True},
                    key=key, alt=alt)


def explain_reason(rows):
    selected = rows[0]
    if selected["usable_days"] < 7:
        st.info(f"{REASON_TEXT['incomplete_week']} {selected['usable_days']}/7 usable days, "
                f"{selected['observed_days']}/7 recorded days.")
    elif selected["denominator"] == 0:
        st.info(REASON_TEXT["empty_denominator"])
    elif selected["expected"] is None:
        st.info(REASON_TEXT["insufficient_comparison_weeks"])
    else:
        st.info("No reviewed topic qualified for the rising-topic ranking this week. Explore the observed shares below.")


def radar_page(weeks, evidence):
    st.header("Trend Radar")
    st.caption("Weekly changes in share among observed new India chart entrants.")
    if not weeks:
        st.info("The archive contains no display weeks for this Radar release.")
        return
    default = evidence["latest_example"] or max(weeks)
    options = sorted(weeks, reverse=True)
    week = st.selectbox("Archive week", options, index=options.index(default), format_func=week_label)
    selected = weeks[week]
    cards = sorted((r for r in selected if r["reason"] == "eligible"),
                   key=lambda r: (-r["momentum"], r["topic_id"]))
    if cards:
        st.subheader("Rising topics")
        chart = go.Figure()
        labels = [r["label"] for r in cards]
        chart.add_bar(name="Observed", x=labels, y=[r["count"] for r in cards], marker_color=ACCENT)
        chart.add_bar(name="Expected", x=labels, y=[r["expected"] for r in cards], marker_color=PALE)
        chart.update_layout(barmode="group", yaxis_title="New entrants", xaxis_tickangle=0)
        plot(chart, alt="Observed and expected new entrants for ranked topics", key="weekly-rank", height=255)
        st.dataframe([{"Topic": r["label"], "Observed": r["count"], "Expected": round(r["expected"], 1),
                       "Entrant share": f"{r['count']}/{r['denominator']} · {percent(r['share'])}",
                       "Channel names": r["contributors"]} for r in cards],
                     hide_index=True, width="stretch", key="weekly-table")
    else:
        explain_reason(selected)

    ordered = [*cards, *sorted((r for r in selected if r not in cards),
                               key=lambda r: (r["topic_id"].endswith((":other", ":unassigned")), r["label"]))]
    by_id = {r["topic_id"]: r for r in ordered}
    st.subheader("Topic history")
    topic = st.selectbox("Topic", list(by_id), format_func=lambda key: by_id[key]["label"],
                         key=f"radar-topic-{week}")
    current = by_id[topic]
    st.caption("Largest contributing channel-name share this week · "
               f"{percent(current['largest_share'])}")
    if not cards and current["reason"] in REASON_TEXT and current["usable_days"] == 7:
        st.caption(REASON_TEXT[current["reason"]])
    elif current["reason"] in {"below_support", "concentrated", "nonpositive_momentum"}:
        st.caption(REASON_TEXT[current["reason"]])
    history = [r for group in weeks.values() for r in group if r["topic_id"] == topic]
    figure = go.Figure(go.Scatter(x=[r["week_start"] for r in history], y=[r["share"] for r in history],
                                  mode="lines+markers", connectgaps=False, line_color=ACCENT,
                                  hovertemplate="%{x|%d %b %Y} · %{y:.1%}<extra></extra>"))
    for r in history:
        if r["usable_days"] < 7:
            figure.add_vrect(x0=r["week_start"], x1=date.fromisoformat(r["week_start"])+timedelta(days=7),
                             fillcolor=MISSING, opacity=.38, line_width=0, layer="below")
    figure.update_xaxes(type="date", nticks=5, tickformat="%d %b")
    figure.update_yaxes(tickformat=".0%", title="Entrant share", rangemode="tozero")
    plot(figure, alt="Weekly entrant share. Incomplete weeks have grey background and gaps in the line.",
         key="topic-history")
    st.caption("Grey bands mark incomplete weeks. Topic labels describe approximate title groups.")
    if current["comparison_weeks"]:
        comparators = " · ".join(week_label(v) for v in current["comparison_weeks"].split("|"))
        st.caption(f"Comparison weeks · {comparators}")


def support_table(support):
    return [{"Split": name.capitalize(), "Cases": support[name]["n"],
             "Sustained": support[name]["positives"], "Other": support[name]["negatives"]}
            for name in ("training", "calibration", "evaluation")]


def replay_page(cases, support):
    st.header("Persistence Replay")
    st.caption("Historical replay cases with source identifiers omitted.")
    category_options = sorted(support)
    category = st.selectbox("Category", category_options, index=category_options.index("Entertainment")
                            if "Entertainment" in category_options else 0)
    subset = cases.get(category, [])
    info = support[category]
    if not subset:
        st.info("This category has no historical evaluation cases.")
        st.dataframe(support_table(info), hide_index=True, width="stretch")
        return
    by_id = {row["case_id"]: row for row in reversed(subset)}
    selected = st.selectbox("Replay case", list(by_id),
                            format_func=lambda key: f"{date_label(by_id[key]['t0'])} · {key}",
                            help="The first day the archive recorded this video on the India chart.")
    row = by_id[selected]
    score, baseline = st.columns(2)
    score.metric("Calibrated score", percent(row["probability"]))
    baseline.metric("Category prior", percent(row["category_probability"]))
    st.caption("Pooled-model estimates at first recorded chart appearance. The target was at least three "
               "recorded chart days in eight calendar days starting that day.")
    if not info["supported"]:
        st.warning("Limited category validation")
    st.write(f"**Observed result** · {'Sustained' if row['outcome'] else 'Fewer than three chart days'}"
             f" · {row['observed_days']} of 8 calendar days recorded")
    st.subheader("Score factors")
    st.caption("Factors that raised or lowered this model score relative to the training reference.")
    score_factors_chart(row, key="explanation")
    with st.expander("Category sample support"):
        st.dataframe(support_table(info), hide_index=True, width="stretch", key="replay-support")


def score_factors_chart(factors, *, key):
    values = [factors[name] for name in CONTRIBUTIONS]
    figure = go.Figure(go.Bar(x=values, y=GROUPS, orientation="h",
                              marker_color=[ACCENT if v >= 0 else ORANGE for v in values],
                              hovertemplate="%{y}: %{x:+.3f} log-odds<extra></extra>"))
    figure.update_yaxes(autorange="reversed")
    figure.update_xaxes(title="Signed contribution to calibrated log-odds", zeroline=True)
    plot(figure, alt="Four signed score factors relative to the training reference", key=key, height=255)


def scenario_page(scorer, support):
    st.header("Try a video")
    st.caption("Explore a scenario using the model trained on India's 2017–18 Trending chart. "
               "Enter the details as they would be on the video's first day on that chart.")
    with st.form("video-scenario"):
        categories = sorted(scorer["categories"])
        category = st.selectbox("Video category", categories, index=categories.index("Entertainment"))
        left, right = st.columns(2)
        views = left.number_input("Views", min_value=0, value=100_000, step=1, key="scenario-views")
        age = right.number_input("Days since upload", min_value=0, value=2, step=1)
        likes = left.number_input("Likes", min_value=0, value=2_500, step=1)
        comments = right.number_input("Comments", min_value=0, value=100, step=1)
        ratings_disabled = left.checkbox("Ratings disabled")
        comments_disabled = right.checkbox("Comments disabled")
        entries = st.number_input("Channel's new Trending entries in the prior 28 days", min_value=0,
                                  value=1, step=1, help="Count other videos from this channel that first "
                                  "appeared on the India Trending chart in that period.")
        submitted = st.form_submit_button("Estimate persistence", type="primary")
    if submitted:
        features = first_appearance_features(views, age, likes, comments, entries,
                                             comments_disabled, ratings_disabled)
        logit, factors = score_features(scorer, {"category": category, **features})
        st.metric("Historical model estimate", percent(float(expit(logit))))
        st.caption("Estimated chance of appearing on at least three chart days within eight calendar days, "
                   "including the first appearance day. Treat this as a historical comparison.")
        if not support[category]["supported"]:
            st.warning("The archive had too few examples to validate scores for this category on its own.")
        st.subheader("What moved the score")
        st.caption("Bars show which details raised or lowered the score relative to the model's training reference.")
        score_factors_chart(factors, key="scenario-explanation")


def calibration_chart(bins, key):
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], name="Perfect agreement", line=dict(color=PALE, dash="dash"),
                    mode="lines", hoverinfo="skip")
    fig.add_scatter(x=[b["mean_probability"] for b in bins], y=[b["observed_rate"] for b in bins],
                    mode="markers", marker=dict(color=ACCENT, size=9), name="Observed bins",
                    customdata=[b["n"] for b in bins], hovertemplate="Average score %{x:.1%}<br>"
                    "Observed %{y:.1%}<br>Cases %{customdata}<extra></extra>",
                    error_y=dict(symmetric=False, type="data",
                                 array=[b["wilson_high"]-b["observed_rate"] for b in bins],
                                 arrayminus=[b["observed_rate"]-b["wilson_low"] for b in bins]))
    fig.update_xaxes(range=[0, 1], tickformat=".0%", title="Mean calibrated probability")
    fig.update_yaxes(range=[0, 1], tickformat=".0%", title="Observed sustained rate")
    plot(fig, alt="Reliability bins with 95% Wilson intervals", key=key)


def methods_page(release):
    e = release.evidence
    f, radar, audit = e["forecast"], e["radar"], e["audit"]
    st.header("Methods")
    st.subheader("Retrospective benchmark")
    st.caption("The later-period results were inspected during design. The paired channel-name bootstrap "
               "describes variability within that historical period and pipeline.")
    table = []
    for model in ("Constant", "B0", "B1", "B2"):
        metric = f["evaluation"][model]
        table.append({"Model": {"Constant": "Training prevalence", "B0": "B0 · Category prior",
                                "B1": "B1 · Category, views and age",
                                "B2": "B2 · Engagement and channel history"}[model],
                      "Dev AP": round(f["dev_pooled"][model]["ap"], 3), "Later AP": round(metric["ap"], 3),
                      "Brier": round(metric["brier"], 3), "ROC AUC": round(metric["roc_auc"], 3),
                      "Log loss": round(metric["log_loss"], 3)})
    st.dataframe(table, hide_index=True, width="stretch", key="benchmark")
    lo, hi = f["bootstrap_interval"]
    st.caption(f"B2 gained {f['ap_gain']:.3f} average precision over B1 "
               f"(95% paired interval {lo:.3f} to {hi:.3f}). The top score decile was "
               f"{percent(f['top_decile_precision'])} sustained versus {percent(f['test_positive_rate'])} overall.")
    split = go.Figure()
    spans = [(f"Development fold {i}", fold["validation"])
             for i, fold in enumerate(f["folds"], 1)]
    spans.extend((name.capitalize(), info) for name, info in f["splits"].items())
    for name, info in spans:
        split.add_scatter(x=info["actual"], y=[name]*2, mode="lines+markers", name=name,
                          hovertemplate="%{x|%d %b %Y}<extra>%{y}</extra>", showlegend=False,
                          line=dict(color=ACCENT if name == "Evaluation" else PALE, width=7))
    split.update_yaxes(autorange="reversed")
    split.update_xaxes(type="date", nticks=5, tickformat="%d %b")
    plot(split, alt="Effective development, training, calibration and evaluation dates", key="splits")
    requested = f["splits"]["evaluation"]["requested"]
    actual = f["splits"]["evaluation"]["actual"]
    st.caption(f"Evaluation requested {date_label(requested[0])} to {date_label(requested[1])}. "
               f"Eligible examples span {date_label(actual[0])} to {date_label(actual[1])}.")
    st.subheader("Calibration and sample support")
    st.caption("Scores are pooled-model estimates. The interval shows bin-level sampling uncertainty.")
    calibration_chart(f["reliability"], "reliability-overall")
    st.dataframe([{"Score range": f"{percent(b['lower'])}–{percent(b['upper'])}", "Cases": b["n"],
                   "Sustained": b["positives"], "Mean score": percent(b["mean_probability"]),
                   "Observed": percent(b["observed_rate"]),
                   "95% Wilson interval": f"{percent(b['wilson_low'])}–{percent(b['wilson_high'])}"}
                  for b in f["reliability"]], hide_index=True, width="stretch", key="overall-bins")
    support = f["category_support"]
    category = st.selectbox("Category support", sorted(support), key="methods-category")
    info = support[category]
    st.dataframe(support_table(info), hide_index=True, width="stretch", key="methods-support")
    if info["supported"]:
        calibration_chart(info["reliability"], "reliability-category")
    else:
        st.info("Limited category validation")
    st.caption("Category reliability requires at least 100 cases and 20 of each outcome in both calibration and evaluation.")
    st.subheader("Archive coverage and source audit")
    chart = go.Figure()
    for status, color in (("usable", ACCENT), ("thin", ORANGE), ("missing", MISSING)):
        matching = [r for r in release.coverage if r["status"] == status]
        chart.add_scatter(x=[r["date"] for r in matching], y=[r["valid_rows"] for r in matching],
                          mode="markers", name=status.capitalize(), marker=dict(color=color, size=7))
    chart.add_hline(y=100, line_dash="dot", line_color=ORANGE)
    chart.update_xaxes(type="date", nticks=5, tickformat="%d %b")
    chart.update_yaxes(title="Valid chart rows")
    plot(chart, alt="Calendar of usable, thin and missing archive days", key="coverage")
    st.write(f"{audit['rows']:,} source rows yielded {audit['valid_video_date_rows']:,} valid snapshots "
             f"and {audit['eligible_videos']:,} forecast-eligible videos. The archive recorded "
             f"{audit['observed_dates']} of {audit['calendar_dates']} days, including {len(audit['thin_dates'])} thin days.")
    with st.expander("Source audit counts"):
        counts = [("Malformed video-ID rows", audit["malformed_rows"]),
                  ("Duplicate valid video/date rows", audit["duplicate_valid_video_dates"]),
                  ("Distinct valid video IDs", audit["first_observed_valid_video_ids"]),
                  ("Warm-up exclusions", audit["warmup_excluded"]),
                  ("Right-censored exclusions", audit["right_censored_after_warmup"]),
                  ("Coverage exclusions", audit["gap_excluded_after_warmup_and_right"]),
                  ("Removed at first appearance", audit["removed_excluded_after_other_filters"]),
                  ("Negative upload ages clamped", audit["clamped_negative_day_lag"])]
        st.dataframe([{"Audit measure": label, "Count": value} for label, value in counts],
                     hide_index=True, width="stretch")
    sensitivity = e["sensitivity"]
    st.caption(f"The earlier missing-day-only policy yielded {sensitivity['eligible']:,} eligible videos "
               f"and later AP {sensitivity['b2_ap']:.3f} for B2 versus {sensitivity['b1_ap']:.3f} for B1. "
               "The release policy also excludes thin days.")
    st.subheader("Topic review")
    st.write(f"The similarity floor assigned {radar['assigned_after']:,} of {radar['observed_after']:,} "
             f"post-fit entrants ({radar['assigned_after']/max(radar['observed_after'], 1):.1%}). "
             f"Published labels cover {radar['reviewed_assignments_after']:,} entrants "
             f"across {radar['reviewed_topics']} reviewed groups.")
    if radar["reviews"]:
        st.dataframe([{"Topic": r["label"], "Title sample": r["sample"], "Relevant": r["relevant"],
                       "Type": "Content series" if r["series"] else "Topic"}
                      for r in radar["reviews"]], hide_index=True, width="stretch")
    st.caption("Assignment coverage measures whether a title cleared the similarity floor. "
               "Review is descriptive archive quality control. Breadth uses exact channel-name values as a proxy.")
    st.subheader("Provenance")
    st.markdown("Mitchell J’s archive is catalogued as CC0. The replay uses the original India members from "
                "Kaggle dataset version 115. [Kaggle data card](https://www.kaggle.com/datasets/datasnaek/youtube-new)")
    for name, checksum in e["source"]["hashes"].items():
        st.caption(f"{name} · SHA-256")
        st.code(checksum, language=None, wrap_lines=True)
    st.caption("Replay cases have source identifiers omitted. Derived values may be linked to the public archive.")


def main():
    st.set_page_config(page_title="India Trending Replay", layout="wide")
    st.title("India Trending Replay")
    release = pinned_release(ROOT / "artifacts")
    if release is None:
        st.error("Release unavailable. Rebuild the artifacts or restore a verified release, then restart the app.")
        return
    identity = release.manifest["release_id"]
    audit = release.evidence["audit"]
    st.caption(f"India chart archive · {date_label(audit['first_date'])} – {date_label(audit['last_date'])}")
    st.caption(f"Release · {identity}")
    weeks, cases = widget_index(identity, release)
    tabs = st.tabs(["Trend Radar", "Persistence Replay", "Try a video", "Methods"],
                  key="surface", on_change="rerun")
    pages = [(radar_page, (weeks, release.evidence["radar"])),
             (replay_page, (cases, release.evidence["forecast"]["category_support"])),
             (scenario_page, (release.scorer, release.evidence["forecast"]["category_support"])),
             (methods_page, (release,))]
    for tab, (page, inputs) in zip(tabs, pages, strict=True):
        if tab.open:
            with tab:
                page(*inputs)
    log_readiness(identity)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    main()
