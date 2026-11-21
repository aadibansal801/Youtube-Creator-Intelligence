# YouTube Creator Intelligence · India
**Three-day release specification · Revision 2 · Audit-resolved design · 21 November 2026**

## 1. The product to ship

Ship **India Trending Replay**, an interactive dashboard for the historical India YouTube Trending chart. It answers two questions with real data:

1. **What was rising that week?** Trend Radar clusters titles, ranks topics whose share of new chart entrants increased, and shows how many different channel names contributed.
2. **Which videos were likely to stay on the chart?** Persistence Replay shows what a model could estimate at a video’s first recorded chart appearance, its strongest contributing factors, and what the archive subsequently recorded.

The product uses **one fixed dataset, one classifier, one NLP pipeline, and one Streamlit app**. Train and compute artifacts offline. The app reads those artifacts and runs without an API key, database, GPU, queue, scheduler, creator recruitment, or paid service. The product name, date range and interfaces identify it as a historical replay. The three-day release ends at a deployable archive dashboard with working ML results, reproducible from the source data.

| Scope decision | Locked choice |
|---|---|
| Dataset | Mitchell J’s original Kaggle `datasnaek/youtube-new`, release 115. Use `INvideos.csv` and `IN_category_id.json` only. |
| Prediction target | Among videos with a first recorded India chart appearance, **at least 3 recorded chart days in the 8 calendar days beginning at that appearance**. This includes appearance day and requires at least two later observed chart days. Re-entries count. |
| Scoring time | First chart snapshot, called `t0`. The archive has day granularity. |
| Trend target | The change in **share of observed new entrants** in the selected archive week against four comparable earlier weeks. |
| Release mode | Historical. A standalone research dashboard using fixed-source artifacts, with no live YouTube ingestion or personalized creator forecast. |
| Demo flow | Pick June 4–10, 2018 in Trend Radar. Open an audited topic. Switch to Persistence Replay and select a scored example. Open Methods and confirm the baseline improvement and source audit. |

## 2. The data question is settled for this release

### 2.1 Retrieved and checked

Downloaded the **original Kaggle ZIP**, opened both India members, and audited rows. Kaggle’s dataset metadata reports creator Mitchell J, dataset version 115, and **CC0: Public Domain**. The publisher’s collector calls the official YouTube Data API with `chart=mostPopular`, `regionCode` and pagination. The CSV also matched the bytes in a public mirror. The mirror’s category JSON had a different checksum, so the implementation pins the original Kaggle category file. CC0 applies to rights the publisher can dedicate. The public build ships calculated summaries and replay cases with source identifiers omitted, with no raw videos, thumbnails, descriptions or copies of the underlying tables. This research release operates independently of a YouTube API client. [Kaggle data card][kaggle] · [Kaggle metadata endpoint][metadata] · [Publisher collector][collector] · [CC0 scope][cc0]

| Measured item | Result |
|---|---:|
| Source rows and columns | 37,352 rows × 16 columns |
| Archive dates | 14 Nov 2017–14 Jun 2018 |
| Present days / calendar days | 205 / 213 |
| Days with zero source rows | 8 |
| Present days with fewer than 100 valid distinct video rows | 3 |
| Malformed video-ID rows | 518 |
| Duplicate valid video/date rows | 4,569 |
| Distinct valid video/date rows | 32,265 |
| Unique valid video IDs before labels | 16,305 |
| Model-eligible videos after coverage and censoring checks | 8,802 |
| Sustained outcomes in eligible rows | 2,339 (26.6%) |
| Historical test cases | 1,033 videos, 268 positives, 336 distinct channel-name values |

**Source gaps.** 10–11 Jan and 8–13 Apr 2018 have zero rows. Three thin days have 56, 49 and 92 valid distinct video rows, respectively, on 15 Mar and 14–15 May. The clean archive has a median of 161 valid distinct rows per recorded day, and the largest recorded day has 200. The 100-row coverage floor flags unusually thin collections. An eligible day still represents the observed chart sample. A sensitivity run using the eight missing dates alone produced 10,926 eligible rows and the same model decision.

| Original member | SHA-256 |
|---|---|
| `INvideos.csv` | `008313f3feb80dc94cbd3112437dfc9b4ab6a5c7bd5c892ab3c85e6582137b29` |
| `IN_category_id.json` | `f857cd2b580ebe12e5b290f331fe2aac21ae4200ced4c9e03a317de47100752f` |

**Repeat the check.** The companion preflight includes `fetch_data.py`, `verify.py`, `radar_probe.py`, pinned Python dependencies, topic labels and the observed JSON outputs. The fetch command extracts only the two India members, verifies both hashes, and reuses verified files on rerun. It also accepts a local copy of the Kaggle ZIP. No dataset files are bundled in the project.

### 2.2 Live coverage and rejected candidates

| Source or strategy | What it can support | Three-day decision |
|---|---|---|
| Current YouTube `mostPopular` in India | Google changed the feed on 21 July 2025 to videos from Trending Music, Movies and Gaming. Official charts are subject-specific. The public India chart shell responds, and official coverage is documented. We did not validate authenticated API responses or current daily counts. [API revision history][chart-change] · [YouTube Charts documentation][charts] | The archive has a known denominator and measured historical validation. It is the sole release data source. |
| Owner Analytics/API data | Authorized channel reporting with a different target, access scope and delivery clock. Derived analytics and extended storage can require approval, and aggregation has separate rules. [Analytics reports][analytics] · [Developer policies][policy] · [Derived metrics policy][derived] | Leave owner feeds out of the release. The historical product works without OAuth, creator data or extension approval. |
| Rishav’s larger “updated daily” archive | The original Kaggle API metadata lists release 1346, updated **15 April 2024**. It is a historical candidate with different coverage and duplicate semantics. [Rishav Kaggle metadata][new-archive] | Avoid a second dataset and stick to the archive already audited and fitted. |
| Search sampling or search-interest feeds | Search samples or search interest have a different denominator from chart entrants. | Keep the product question tied to observed chart entrants. |

### 2.3 What prior projects contributed

| Prior work | Useful strategy | Application here |
|---|---|---|
| McGlash, *YouTube Trending Analysis* | Studied chart duration and observed relationships between upload age and persistence in a Kaggle-based chart project. [Project][duration-project] | Use first-appearance upload age as a baseline feature. Calculate the outcome in a fixed forward window and seal it away from scoring inputs. |
| Lyu, Cheng, Huang and Zhang, *Data Analysis of Trending YouTube Videos* | Explored categories, engagement and country coverage using the same historical archive. [Project][ece-project] | Keep source and category evidence visible and focus on India. Build the classifier at one-row-per-video grain after an audit. |
| *YouTube Trending Analytics* | Separates application-facing metrics and charts from the raw Kaggle inputs. [Project][dashboard-project] | Compile dashboard artifacts once, serve a light read path, and drop the SQL and BI services. |
| Szabo and Huberman, *Predicting the Popularity of Online Content* | Tested how early measurements relate to subsequent YouTube popularity. [Paper][early-views] | Benchmark first-snapshot views first and report the measured incremental benefit of engagement and channel history. |
| BERTopic and rolling-origin evaluation | Separates cluster formation and interpretable labels. Chronological origins reflect availability of earlier evidence. [BERTopic][bertopic] · [Rolling-origin evaluation][rolling] | Retain interpretable keywords and past-only vectors. The verified sparse CPU pipeline fits the deadline without transformers or UMAP. |

## 3. The only data flow

```mermaid
flowchart TD
    K["Pinned Kaggle archive"] --> C["Audit and clean snapshots"]
    C --> M["Features, labels and temporal model"]
    C --> R["Topic clustering and weekly trend scores"]
    M --> B["Versioned dashboard files"]
    R --> B
    B --> S["Streamlit dashboard"]
```

**Stack.** Python 3.12, pandas, NumPy, SciPy, scikit-learn, Streamlit, and Plotly. Use `pytest` for data, split, model parity and app smoke tests. Pin the package versions and use one single-threaded build profile for reproducibility where numeric libraries can change cluster IDs. Ship one Streamlit entry point and small artifact files. Streamlit Community Cloud supports deployment from a GitHub repository. The same app is runnable offline from the release bundle. [Streamlit deployment][streamlit]

## 4. Ingestion and the data contract

| Step | Exact rule |
|---|---|
| Fingerprint and schema | Match both SHA-256 values. Require unique CSV column names and the fields used by the two pipelines. Parse `trending_date` using `%y.%d.%m` and parse `publish_time` as UTC. Validate types, nonnegative counters and boolean flags. Treat `trending_date` as the recorded chart date. It has no hourly timestamp. |
| Row identity | Keep video IDs matching `^[A-Za-z0-9_-]{11}$`. Drop the 511 `#NAME?` and 7 `#VALUE!` rows. Report counts. Within a video/date, keep the entire row with greatest `views`, then `likes`, then `comment_count`, then earliest input row. Stable tie-breaking preserves one observed snapshot. |
| Categories | Left-map `category_id` with the original Kaggle JSON. Map observed but absent ID 29 to `Nonprofits & Activism`. Represent any other unmapped ID as `Unknown`. Keep categories marked non-assignable in the JSON. |
| Coverage | Build a continuous recorded-chart-date calendar. A date is usable at 100 or more valid distinct rows. Record zero and thin dates distinctly. Preserve all valid cleaned rows internally to determine the earliest observed date. Expose gaps to the dashboard. |
| Video grain | Each valid video ID represents one example and its earliest observed row supplies `t0`, category, publish timestamp, counters and text. First discovery on a weak date remains the first observed date. It is filtered by the lane’s coverage gate. Use `channel_title` as a documented channel-name proxy. |
| Forecast eligibility | Require a 28-day warm-up from the first archive date, `t0 + 7 days` at or before the final archive date, and all 15 dates in `[t0-7d, t0+7d]` usable. Exclude a video marked removed or errored at first appearance. Audit the 2,560 warm-up exclusions, 440 right-censored, 4,502 coverage exclusions and one removal in that order. |
| Target | Count unique recorded dates for the video on `t0..t0+7d` inclusive. `y = int(count >= 3)`. Keep count, re-entry marker and label out of the feature matrix. A missing archive day makes the whole label window ineligible. |
| Chart vs publish time | Convert publication UTC to IST for a coarse calendar-day age. `age = max(0, t0 - publish_date_IST)`. Count any clamped rows in the data report. Never infer publication-to-trending hours. |
| Determinism | Record input hashes, seed 42, range/config, versions and build Git revision. Build into a staging directory, validate it, then activate the complete bundle by manifest or release directory swap. Preserve the last working bundle during a rebuild. |

## 5. Persistence model and verified results

**Features.** Use category one-hot encoded with unknown categories ignored and standardized numeric features. B1 uses `log1p(views)` and `log1p(age_days)`. B2 adds `log1p(1000 * likes/max(views,1))`, the analogous comment ratio, ratings/comments-disabled flags, and `log1p(28 * channel_entries/usable_history_days)`. Disabled corresponding counts contribute zero before the ratio and retain their flags. `channel_entries` counts prior first observed IDs with the same exact channel-name value on usable dates in `[t0-28d,t0-1d]`. Current-day observations and future history cannot enter this feature. Use the 28-day warm-up for full calendar exposure and report missing/weak dates in that interval.

**Model.** B0 is a category rate shrunk to the fit-set prevalence with 20 prior pseudo-observations. B1 and B2 are `LogisticRegression(C=1,max_iter=1000,random_state=42)`. Fit the preprocessing and model together per fold. B2 is the release champion. For replay probabilities, fit a positive-slope sigmoid calibrator with `LogisticRegression(C=1000)` on margins from the separate calibration window. Keep the underlying model frozen. The two baselines are retained as *evaluation references* and require no live service.

| Stage | Calendar ranges (2018) | Rule |
|---|---|---|
| Development validation | 5–25 Feb, 26 Feb–18 Mar, 19 Mar–15 Apr | Expanding training set for each fold, using only `label_end < validation_start`. The 3,158 eligible validation records have 755 positives pooled. |
| Final model fit | Eligible rows with `label_end < 23 Apr` | 6,686 rows. Processing and model state fit here. |
| Calibration | 23 Apr–6 May | 941 rows and 240 positives. Last eligible label closes before the test range. |
| Historical evaluation and dashboard replay | 14 May–7 Jun | 1,033 eligible records after date-quality filtering. The actual eligible dates are 23 May–7 Jun. Store both requested and actual boundaries. |

**Measured benchmark on the original archive (average precision, higher is better).**

| Model | Development AP | Later historical AP | Later Brier |
|---|---:|---:|---:|
| Constant prevalence benchmark | 0.239 | 0.259 | 0.192 |
| B0 · Smoothed category rate | 0.321 | 0.387 | 0.177 |
| B1 · Category + views + age | 0.469 | 0.521 | 0.163 |
| B2 · Add engagement and trailing channel history | **0.538** | **0.591** | **0.144** |

B2 improved later-period AP by **0.070** over B1. The paired 1,200-sample channel-name bootstrap interval for the gain was **0.028 to 0.116**. The top decile had **70.2%** observed positives against **25.9%** across the evaluation set. The gap-only sensitivity experiment kept B2 ahead (0.605 versus 0.538 later AP). Use these benchmarks for build parity checks. The later period overlaps dates discussed in the earlier design, so it is a retrospective time-based evaluation, with no prospective or contemporary accuracy claim. The bootstrap captures sensitivity to the channel-name sample in that period.

**Local explanation.** Let the transformed feature vector be `x`, the mean transformed training vector be `m`, and the logistic model be `z = intercept + coef·x`. For calibration slope `a` and intercept `b`, the calibrated reference logit is `a*(intercept + coef·m)+b`. Feature `j` contributes `a*coef[j]*(x[j]-m[j])`. Sum into four groups: category, views/age, engagement/disabled flags, and channel history. Verify that base plus contributions reproduces calibrated log-odds before rounding. Show signed contribution bars and a percentage. Wording: “Factors that raised or lowered this model score relative to the training reference.”

**Downgrade behavior.** For the pinned release, an unexpected count, AP shift over 0.005 or parity failure blocks publish. Invalid required artifacts block activation of the entire candidate bundle. An already-running process retains its validated release. A cold start with invalid artifacts displays a release-unavailable state. The failure matrix in section 9 governs serving.

## 6. Trend Radar computation

1. Choose unique first observed IDs on usable dates. Skip the first archive day (already present at collection start) and removed/error rows. The Radar has its own cohort because title clustering and weekly counts do not need resolved outcomes.
2. Normalize titles with Unicode NFC and case-folding. Retain letters, combining marks and digits. Collapse other characters to spaces. Use title-only text and the shipped English/Indic word stop list. Combine char-boundary TF–IDF (3–5 grams, min document frequency 4, 32,000 features) and word TF–IDF (1–2 grams, min document frequency 5, max frequency 28%, 18,000 features). Multiply blocks by 0.65 and 0.35 respectively, stack, and L2-normalize.
3. Fit `MiniBatchKMeans(n_clusters=36,n_init=10,batch_size=512,random_state=42)` only on titles first observed **before 5 Feb 2018**. Normalize centroids and assign subsequent titles by largest cosine similarity. The 10th-percentile fit-set maximum similarity is the unknown threshold. A below-threshold record remains in the denominator as unassigned. Freeze vocabulary, centroids and threshold before the first scored week. Earlier comparison weeks are transformed with that vintage solely to construct the baseline for later scoring.
4. Use the 11 supplied reviewed group labels. Their names come from term weights and a training-period title sample. Overly broad or inconsistent groups stay out of ranked cards. Coherent serial-content groups receive a content-series label and the same concentration gate. Combine unlisted assignments into “Other topics” and keep unassigned as its own count. Cluster labels describe approximate groups, with no title-level certainty claim.
5. Aggregate Monday–Sunday weeks by archive date. A display week and its comparators each require all seven days usable. For each week from 5 Feb, take the four most recent usable prior weeks in the preceding six calendar weeks. If fewer than four exist, show a coverage state and skip momentum.
6. For a topic, compute `n` (current entrants), `N` (all current entrants), `u` distinct channel-name values, and `top_name_share` (largest channel-name contribution divided by `n`). The expected count `E = N*sum(n_history)/sum(N_history)`. Sort by `ln((n+2)/(E+2))`, breaking ties by stable topic ID. Require positive momentum, `n >= 5`, `u >= 3` and `top_name_share <= 0.50`. Show `n/N`, observed and expected counts, contributor breadth, and a share chart across supported weeks. Grey out missing weeks rather than interpolating.
7. The preflight fitted 7,227 historical titles. It assigned 7,741 of 8,756 post-fit titles (88.4%) a cluster at or above the similarity floor. This is assignment coverage, not a precision measure. Use the supplied review labels to keep the publishable Radar focused. The 11 reviewed labels covered 2,393 post-fit records and produced qualifying cards across 12 usable weeks. In the June 4–10 demo week, film trailers accounted for 23 new entrants across 20 channel-name values. Radar presents detected historical increases and does not forecast future demand.

## 7. App and artifact contracts

### 7.1 Dashboard

| Surface | First screen and interactions |
|---|---|
| Trend Radar | Default to the most recent eligible week with cards. Pick an eligible week. Show a ranked chart and table with topic name, observed/expected entrants, share and breadth. Select a topic to see its historical trajectory and the chart’s busiest contributing-name share. |
| Persistence Replay | Filter evaluation examples by category and select a replay case by date and case ID. Show calibrated probability, category prior, observed result, observed days and four explanation groups. Use precomputed scores for the 1,033 cases. Plain-language tooltip defines first recorded chart appearance. |
| Methods | Show dataset provenance and checksums, observed/missing/thin day chart, row counts, split plot, benchmark table and mandatory overall reliability bins with category support. Methods links to the Kaggle data card. Always show the release hash and historical date range. |

Desktop and mobile views use compact controls and fit charts to available width. Show an explicit empty state for a category with no test cases, a coverage message for a week with no score, and a rebuild message for an absent or corrupt artifact. Text in the forecast card is scoped to already-observed historical India chart entrants. Charts and cards use the same precomputed values.

### 7.2 Repository and release files

```text
app.py
fetch_data.py
yci/
  build.py            # single offline build and validation entry point
  data.py             # source verification, parsing, audit and snapshot selection
  forecast.py         # as-of features, test splits, fit, calibrate and explain
  radar.py            # title clustering, reviewed names and weekly scoring
configs/
  topics_reviewed.json
data/raw/             # ignored, downloaded Kaggle members
artifacts/            # release app inputs, no raw media or source CSVs
tests/
requirements.txt       # pin Python 3.12 dependencies
README.md
```

| Release artifact | Contract |
|---|---|
| `manifest.json` | Schema version, dataset hashes, fit/trend boundaries, Git revision, seed, build time, artifact checksums and record counts. The app validates once on startup, with caching keyed by content/release ID. |
| `coverage.csv` | One row per chart date. Unique valid row count and status `usable`, `thin` or `missing`. |
| `topic_week.csv` | Week start, public topic ID and label, counts, denominator, expected count, prior/current shares, contributor count, largest share, momentum and eligibility. Keep comparison window references. |
| `replays.csv` | Stable release-local case ID (sequence after deterministic sort by `t0` and video ID), `t0`, category, model and category probabilities, observed days and outcome, grouped attributions and reference logit. No source video IDs, titles or channel names in the release file. |
| `evidence.json` | Audit counts/exclusions, views of date splits, per-model AP/Brier/ROC-AUC, calibration fit details, reliability bins, quality sensitivity, bootstrap interval, and Radar support. |

Serving the app takes one Streamlit command. The app can start and run offline. Keep app inputs and code in the same release revision. The build runner writes reproducible, schema-checked artifacts. Diagnostic row-level local files stay in an ignored scratch folder.

## 8. Execute in three days

| Day | Work in order | End-of-day gate |
|---|---|---|
| **Day 1 · Data and ML** | Put the preflight scripts and tests in the repo. Fetch or reuse the verified Kaggle archive. Reproduce the audit and temporal benchmark. Port the scoring code into `yci`. Export coverage, evidence and replay cases with source identifiers omitted, including explanations. | 8,802 eligible examples and 1,033 test cases. B2 AP within 0.005 of 0.591. Loader integrity, typed exports, support reporting and explanation parity pass. |
| **Day 2 · Radar and product** | Wire the verified sparse clustering and reviewed labels into the build. Export weekly records. Build three Streamlit tabs, charts, quality states and methods copy. Exercise the June 4–10 demo path. | Taxonomy binding and quality review pass. Complete histories, declining/zero topics, support indicators and empty states render from artifacts. |
| **Day 3 · Release and verify** | Pin dependencies. Run tests and artifact build from a clean clone. Verify startup with the raw data directory unavailable. Test the demo flow at desktop and mobile widths. Publish the approved release from GitHub to Streamlit Community Cloud or hand over the same portable app bundle if hosted deployment is unavailable. | Clean-install, concurrency and rollback checks pass. Deliver a release URL or portable bundle with recorded acceptance evidence. |

**Commands the implementation must support**

```bash
python -m pip install -r requirements.txt
python fetch_data.py data/raw
python -m yci.build --data-dir data/raw --output artifacts
python -m pytest -q
python -m streamlit run app.py --server.headless true
```

**Acceptance tests.**

- Duplicate snapshots reverse input order and still prefer the defensibly higher snapshot unless all ordering values tie. Invalid IDs cannot enter either output lane.
- A gap in either forecast coverage window censors the row. A thin week cannot produce a momentum card. Late, missing and true-zero counts keep separate meanings.
- Any added later-day row outside the as-of window leaves the first-snapshot features unchanged. Future label columns cannot enter the estimator. Last train label end is strictly before validation start, and calibration labels close before the first test date.
- Identical histories produce identical fitted sample counts and recorded split IDs. AP and artifact record counts meet the gates. Cohort calculation does not count later re-appearance as a fresh entrant.
- Unknown topics stay in the share denominator. Hidden or undersupported groups stay out of the rank, with their aggregate share represented. Momentum matches a hand-calculated fixture. App handles one and zero qualifying topics.
- Replays reconstruct model log-odds, app pages load with only release files, and the artifact bundle contains no raw dataset, model pickle, API key, source IDs or video metadata dumps.

**Cut line.** Protect the two core capabilities and Methods. Features from the wider architecture that fall outside this release are Shorts/live models, future upload drafts, weekly market predictions, breakout-view targets, personalized recommendations, SHAP, external connectors, auth, SQL, job queues and model registries. Keep the next feature behind a demonstrated product need and a source that can support it. Start with the verified dataset and benchmark in the companion preflight.

## 9. Binding implementation and release contracts

These contracts resolve the production audit and govern abbreviated descriptions elsewhere in this document. The preflight establishes experimental results. Production readiness requires implementing and testing these contracts. Preserve the fixed dataset, one classifier, sparse topic model and single Streamlit app.

### 9.1 Verified dataset installation and loader

Every build, forecast and Radar entry point calls one shared `load_verified_dataset()` function. Resolve a completed dataset directory once and verify both pinned hashes before parsing. Abort with a named integrity error on mismatch. Computing and displaying a hash is insufficient. Experimental alternate datasets require an explicit separate dataset identity and cannot generate this pinned release.

Inspect the raw CSV header before pandas can rename duplicate columns. Require expected columns and nonempty identifiers, titles and channel names. Empty descriptions remain permitted. Parse counters as finite nonnegative integers, category IDs as integers, flags through an explicit true/false map, and dates with the documented formats. Reject invalid booleans, timestamps and numerics. Apply the known malformed-ID filtering only after schema validation. All lanes share this parser.

Stage downloads in a temporary sibling directory. Reject duplicate expected ZIP member names and enforce configured download and extracted-member size ceilings above the measured sizes. Verify both members before installation. Write a completion manifest and rename the completed directory to `data/datasets/<dataset_id>`. Under an exclusive installer lock, write and flush a temporary `data/current.json`, then atomically replace the pointer on the same filesystem. Readers resolve only completed immutable directories. A crash preserves the prior pointer. An interrupted first installation remains unavailable until retry. Recheck hashes when reusing a cached dataset. Retain a verified local source archive for reproducible offline rebuilds where permitted.

### 9.2 Typed outputs and dashboard parity

Return a `ForecastResult` containing the fitted pipeline and calibrator within the build process, ordered split membership, training-reference vector, evaluation predictions, observed-day counts and explanation inputs. Return a `RadarResult` containing taxonomy identity, assignments, complete weekly records and review evidence. Lightweight dataclasses and explicit validators are sufficient.

The estimator receives only the explicit feature allowlist. Keep label fields in a separate table. Materialize each replay record once from the fitted pipeline, retaining full-precision margin, calibrated logit, probability, reference logit, four grouped contributions, baseline probability, observed-day count and outcome. Recompute evaluation metrics from exported probabilities and outcomes. The dashboard reads these records directly. Assert unique natural keys and deterministic row ordering.

Build every required dashboard artifact from these results. The preflight summary JSON cannot serve as the application dataset. Build-only models and internal row identifiers stay in an ignored local folder. The release contains only the allowlisted public CSV/JSON fields.

### 9.3 Calibration and category support

Require finite sigmoid coefficients and strictly positive slope before export. A failure blocks the candidate probability release rather than silently selecting another model. Check all probabilities are finite and in `[0,1]`. Require explanation contributions plus reference value to reproduce calibrated log-odds within `1e-8`, and its sigmoid to match exported probability within `1e-10`.

Export five approximately equal-frequency overall reliability bins. Keep tied scores together, permitting fewer bins when necessary. Each bin includes boundaries, sample and positive counts, mean probability, observed rate and Wilson interval. Include Brier and log loss alongside ranking metrics.

Export training, calibration and evaluation support by category, including absent categories. The initial support threshold requires at least 100 calibration examples with 20 of each class, and the same support in evaluation. This establishes sample support only. All category views describe scores as pooled-model estimates. Below threshold, show “Limited category validation” beside the score and display actual support. Small slices receive no separately fitted calibrator. Category reliability plots appear only where supported.

The missing-day-only evaluation was inspected before adding the thin-day floor and rerunning the later period. Record both policies, results and decision order in the internal experiment ledger. Methods describes the result as a retrospective benchmark. The channel-name bootstrap interval describes variability conditional on that inspected period and selected pipeline. Freeze the current configuration for implementation. Use development folds for future tuning. A correction that legitimately changes benchmark values creates a documented experiment revision. Independent generalization claims require a genuinely unused evaluation population. Preserve requested and effective split dates and membership hashes.

### 9.4 Taxonomy identity and review

Bind labels to `taxonomy_id`, computed from a canonical manifest containing source hashes, ordered training-ID hash, normalization and stop-list hash, fitted vocabulary/IDF hashes, centroid-array hash, similarity threshold, seed and numerical dependency lock hash. Array hashing includes dtype, shape and byte order. Record review version and reviewer with the mapping. Fixed seeds support reproducibility, while the fingerprint enforces compatibility.

The original eleven labels become release mappings only after they are bound to the reproduced taxonomy and reviewed. A different fingerprint rejects the previous mapping. Validate unique cluster IDs, valid ID range and nonempty names. Excluded clusters receive explicit reasons and flow into Other. Configuration failures block activation.

For each published group, inspect up to 20 deterministic post-fit examples, including up to five lowest-similarity assignments and a seeded sample from the remainder spread across dates where available. Record relevance judgments, internal source IDs, reviewer, date and confusion patterns. Publication requires at least ten reviewed examples and 80% relevant examples. Broaden and re-review a failing label or exclude the group. Review requiring additional language expertise remains pending. This is descriptive archive quality control. Report actual sample sizes and coverage without claiming an independent NLP benchmark.

Series labels remain explicit. Public exports contain reviewed aggregate labels and statistics. Detailed review records remain build-only. If review changes group/card counts, regenerate Radar evidence and choose the latest qualifying demo week. Preserve forecast benchmark checks independently.

### 9.5 Complete histories and empty states

Export the full display-week grid crossed with each published topic, Other and Unassigned. Topic identity contains taxonomy identity and cluster ID. Include zero-count and declining observations independently of ranking eligibility.

For a fully observed week, zero count is an observed zero. Share is zero when the denominator is positive. Largest contributor share is null at zero count. For incomplete weeks, analytic counts/shares/momentum are null and separate diagnostics show observed days. A complete week with zero entrants has zero counts and null shares. A week lacking four eligible comparison weeks retains observed counts but has null expected count and momentum.

Store exact comparison weeks. Use reason codes in a defined precedence order: `incomplete_week`, `empty_denominator`, `insufficient_comparison_weeks`, `aggregate_group`, `below_support`, `concentrated`, `nonpositive_momentum`, `eligible`. Preserve valid negative momentum in the grid. Other and Unassigned never become ranked cards.

Published-topic counts plus Other and Unassigned must equal the denominator for every complete week. Charts break at incomplete weeks and retain zero/declining weeks. If no cards qualify, show descriptive history and the reason. If no scoreable week exists, select the latest observed week and show its coverage state. Handle an entirely empty dataset as a build validation error. Avoid choosing the last item of an empty mapping.

### 9.6 Release consistency and activation

Use schema version 2 with shared required fields, types, nullability and natural-key definitions. Required files are manifest, coverage, topic-week grid, replay records and evidence. Natural keys are date, `(week_start, topic_id)` and case ID. Validate cross-file counts, source identity, taxonomy identity and probability/metric parity.

The canonical manifest contains source and configuration hashes, taxonomy ID, build-input Git revision, dependency-lock hash, schema version, artifact hashes, sizes and row counts. Compute `release_id` from those semantic fields, excluding itself and wall-clock build metadata. Record build time separately. The code revision identifies the build input so packaging avoids a self-referencing commit hash.

Build in `artifacts/.staging/<run_id>`, validate, then rename to `artifacts/releases/<release_id>`. Activate an atomic `artifacts/current.json` pointer under an exclusive build lock. Bundle matching code, dependencies and immutable artifacts for hosted deployment. Resolve one release at process startup and pin it until restart. Cache using that release ID. Session filters operate on copies or immutable views.

Reject unknown schemas, missing required files, duplicate keys, checksum mismatches and inconsistent manifests before rendering data. Manifest paths must resolve to fixed basenames inside the release directory. Checksums detect corruption and mixed artifacts. Reviewed source-control/deployment revisions establish publisher trust.

| Condition | Required behavior |
|---|---|
| Candidate build failure | Nonzero exit with stage and reason. Current release stays active. |
| Invalid required artifact on cold start | Release-unavailable page and failed readiness. |
| Existing validated process during failed build | Continue serving its pinned release until controlled restart. |
| Valid empty Radar | Successful release with descriptive empty state. |
| Optional development trace absent | Omit that diagnostic. Required evaluation evidence still exists. |
| Label/taxonomy mismatch | Reject candidate before activation. |
| Rollback | Restore matching prior code, dependency lock and complete bundle, restart and verify the release ID. |

### 9.7 Public records and serving boundary

Use “replay cases with source identifiers omitted” throughout the product. Derived fields may be linked to the public archive, so the design provides no anonymity guarantee. Enforce a public column allowlist and scan exports for prohibited source fields and credentials. Internal examples and raw tables stay outside the public artifact directory and source control.

Serving has read-only artifact access. Controls select known validated categories, dates, topic IDs and case IDs. They cannot choose filesystem paths, upload models, download datasets or invoke builds. Render source-derived text using escaped Streamlit text components. Keep fitting, feature generation and other expensive preparation outside interactive reruns.

### 9.8 Operations and release evidence

Lock the full Python 3.12 environment, including Streamlit, Plotly, numerical libraries, timezone data and test dependencies. Commit a resolved lock generated from a clean installation and verify it on the deployment platform. Preserve tested numerical versions unless a documented experiment revision requires a change.

Emit structured build logs for download, source validation, preparation, forecast, Radar, export, release validation and activation. Include run/release IDs, durations, counts and named failures. Keep debugging tracebacks in build logs. Avoid source titles, channel names and credentials in public logs/UI errors. Serving logs startup, accepted release ID and validation failures.

CI checks source integrity, temporal boundaries, calibration, taxonomy binding, schema parity and activation behavior. Run app smoke tests with raw data and build-only models unavailable. Exercise all three tabs, filters and empty states with Streamlit test facilities. Browser checks cover 390px and 1440px widths. Run five concurrent browser sessions changing filters for five minutes against the deployment candidate. Initial acceptance requires zero unhandled errors, p95 warm interaction completion below two seconds and memory usage below the host allowance. Record measured results rather than assuming these targets pass.

Readiness requires valid required artifacts and successful page rendering. Log readiness and release ID, and verify the displayed ID after deployment. Use host error logs and an external availability check where supported. Retain current and previous complete bundles with matching code and locks. Test rollback with an invalid candidate fixture before shipping. Restore exact artifacts during recovery, avoiding incident-time retraining.

## 10. Audit closure checklist

| Finding | Required acceptance evidence |
|---|---|
| 1 · Insufficient outputs | Typed exports contain every dashboard field and exported predictions reproduce evidence metrics. |
| 2 · Unstable labels | Changed taxonomy fingerprint rejects old mapping. Review binds names to the accepted taxonomy. |
| 3 · Integrity bypass | Either direct pipeline entry rejects a modified source member before parsing. |
| 4 · Inspected evaluation | Ledger records exposure and policy sequence. Methods states retrospective evaluation. |
| 5 · Category support | Overall reliability and per-category counts/low-support flags render. |
| 6 · Missing histories | Zero/declining weeks survive export. Other/Unassigned reconcile to the denominator. |
| 7 · Semantic quality | Every published label passes documented review and actual coverage is displayed. |
| 8 · Invalid calibrator | Nonfinite/nonpositive-slope fixture blocks release. Probability/explanation parity passes. |
| 9 · Empty/config handling | Empty Radar renders. Invalid label configuration yields a named build failure. |
| 10 · Partial installation | Interrupted activation preserves a completed snapshot or explicit unavailability. |
| 11 · Release inconsistency | Mixed artifacts fail validation. Cache pins one release and rollback restores a matching bundle. |
| 12 · Anonymity claim | Identifier-omission wording and public-field allowlist pass review. |
| 13 · Operations missing | Clean-install, app, concurrency, logging and rollback evidence recorded. |

Store gate results, commands, environment and release ID in an internal release checklist. The design resolves all thirteen findings through these implementation contracts. Closure requires their tests and reviews to pass during implementation.


[kaggle]: https://www.kaggle.com/datasets/datasnaek/youtube-new
[metadata]: https://www.kaggle.com/api/v1/datasets/view/datasnaek/youtube-new
[collector]: https://github.com/mitchelljy/Trending-YouTube-Scraper/blob/master/scraper.py
[cc0]: https://creativecommons.org/publicdomain/zero/1.0/
[chart-change]: https://developers.google.com/youtube/data/revision_history#july-10-2025
[charts]: https://support.google.com/youtube/answer/9014376
[analytics]: https://developers.google.com/youtube/analytics/channel_reports
[policy]: https://developers.google.com/youtube/terms/developer-policies/
[derived]: https://developers.google.com/youtube/terms/derived-metrics-policy
[new-archive]: https://www.kaggle.com/api/v1/datasets/view/rsrishav/youtube-trending-video-dataset
[duration-project]: https://github.com/McGlash/YouTube-Trending-Analysis
[ece-project]: https://github.com/lychengrex/Data-Analysis-of-Trending-Youtube-Videos
[dashboard-project]: https://github.com/lovely-l/youtube-trending-analytics
[early-views]: https://arxiv.org/abs/0811.0405
[bertopic]: https://arxiv.org/abs/2203.05794
[rolling]: https://otexts.com/fpp3/tscv.html
[streamlit]: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
