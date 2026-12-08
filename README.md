
* 🌍  Valencia, Spain
* 🖥️  LinkedIn [Carlos Canut](http://www.linkedin.com/in/carlos-canut-06b322181)
* ✉️  You can contact me at [canutdominguez@gmail.com](mailto:canutdominguez@gmail.com)
# Task: build a reusable V7 feature experiment notebook around our existing training pipeline

Work directly in this repository. Inspect the original recommendation training notebooks, refactored V1/V6 feature builders, hypothesis_validation notebook and outputs before coding. Implement the notebook and reusable Python helpers, not just a plan. Use the attached sample helpers as a reference; adapt them to our real code. Do not claim a model improvement until actual validation runs support it.

## Goal and boundaries

I want to edit a small configuration cell to choose new feature groups or individual columns, then run baseline-versus-new-feature experiments and get comparison tables/charts automatically. New feature names start with `V7_`, with hypothesis metadata H1–H5. Use exactly the same model type and training stages as the existing pipeline. LambdaRank is a later, separate experiment; do not change objectives, negative sampling or eligibility during feature experiments.

First print a compact integration map: actual notebook/module, function/cell, purpose and adapter used for data loading, feature generation, feature-list assembly, negative sampling, split creation, preprocessing, tuning, model fitting, scoring and evaluation. Reuse those stages. Do not assume LightGBMClassifier versus Booster versus multiple product models: inspect the code. If a critical detail cannot be found, isolate the missing adapter, report exactly what is missing and do not invent it.

## Evidence guiding the experiments

- H1 supported: 57.3% of customers with >=2 policies have fewer recorded purchase dates; policy/date Spearman 0.615 in those customers. Bundles differ from repeated visits. Many dates are month-start records, so call them recorded dates, not proven shopping sessions.
- H2 supported: new-only versus repeat-only median gap 1,158 versus 365 days. Product mix differs; channel barely differs. Last-occasion type is worth testing but not established as predictive.
- H3 supported descriptively: age/channel product mix differences persist within years. Several segment features already exist. Avoid simply renaming existing features as new information.
- H4 supported, including an aggregate predictive check: recent popularity beats lifetime popularity at every examined snapshot. This is NOT proof of incremental personalised-model improvement. Existing 90-day popularity may already capture it. Recent transition features and alternative windows are the main incremental candidates.
- H5 partly supported for any/same-family acquisition, not supported for new-family under the specified rules. Group ordering changes; much of the contrast is new versus returning customers. Prioritise simple tenure/bundle ingredients, not a claim that a four-group classifier will improve the model.
- Source is ~27.4M rows / 7.34GB, slim cache ~0.60GB. Keep full-source aggregation in existing DuckDB/Spark; load reduced model/feature tables into pandas. Avoid collecting full source or duplicating model frames across processes on a 32GB machine.

## Immutable comparison contract

1. Extract and explicitly store `V1_FEATURES` and `V6_FEATURES` from existing feature selection code. A version tag is metadata, not a reliable prefix selector for old columns. Resolve whether V6 already includes V1. Create the exact separate V1 and V6 baselines; add V1+V6 union only if meaningful and requested. Never assume V6-only means dropping inherited V1 columns.
2. Preserve each baseline's original preprocessing, objective, weights, tuning budget, parameters, early stopping and scoring. If V1 and V6 differ beyond features, compare each new experiment with its OWN matching baseline. Freeze baseline-selected hyperparameters for the first feature comparison. Later tune shortlisted sets with equal search budgets on training/internal validation only.
3. Freeze row IDs, labels, candidate products, negative samples, query roster, split assignment and seeds once. Training negatives may be sampled exactly as before; evaluate on the full SAME eligible candidate list for all runs, never resampled negatives. Keys: `(snapshot, customer_id, product4)`; query: `(snapshot, customer_id)`.
4. Use separate training/internal early-stop data and outer evaluation data. Fit imputers/encoders/learned transforms on training only. Never early-stop or tune on the final untouched test. Keep random seeds fixed across paired experiments; initial smoke run seed 42, then configurable seeds e.g. 42/43/44.
5. Audit actual temporal ordering. Screenshots show 2024-01-01 and 2026-01-01 as train, 2025-01-01 as valid. Do NOT silently call that future validation. Reproduce as a labelled legacy benchmark if required, and separately define a forward-time evaluation whose training label windows end before evaluation starts. Report the actual plan and any split changes. Customers may recur across different snapshots; the same query must not appear in multiple split partitions.
6. At snapshot S, derive features only from events `< S`. Labels are in `[S, S+90 days)`. A label window is evaluable only when its last day is at/before the confirmed cutoff. Current cutoff: 2026-10-31. ANN volumes after June 2026 may be incomplete: flag affected windows, report sensitivity or select unaffected windows. Never treat file extraction date as a completeness guarantee.
7. Retain eligibility as configured in the existing pipeline; the hypothesis analysis used customers with a purchase in `[S-365,S)`. Do not generalise H5 to dormant customers without a separate evaluation. Candidate filtering, ownership exclusion, and product-family mapping remain unchanged.
8. Labels and keys must never enter feature lists. Validate joins as many-to-one, assert no lost/duplicated candidate rows, fail on requested missing features, missing baselines, or conflicting names. Test boundary dates and invariance to added future events.

## Helper architecture: small and reusable

Create `feature_builders.py`, `experiment_helpers.py`, `v7_feature_experiments.ipynb`, and a short README. Prefer functions plus a few dataclasses over an elaborate framework.

- `FeatureSpec`: physical column, version, hypothesis tags, grain, definition, history window, missing policy, existing equivalent, builder version. Tags may overlap. Store a shared feature once.
- `FeatureRegistry`: explicit baseline lists; add/register; resolve tag sets and individual include/drop lists; display inventory. Unknown tags/columns and accidental duplicate experiment sets must fail. If repo already has V7-prefixed features, preserve them and distinguish new work with namespace/build version (e.g. `V7_EXP_H1_...`) rather than overwrite.
- `FeatureContext` / cached build functions: source reference, snapshot, query/candidate keys and config. Build requested blocks once per snapshot and reuse across experiments/seeds. Cache key includes source fingerprint, cutoff, snapshot, parameters, mapping version and feature code hash. Existing cache metadata must match; no stale cache reuse.
- `ExperimentSpec`: name, baseline, add_tags, add_features, drop_features; optional explicit ablation/replacement description. No model-changing config in first-round group experiments.
- `TrainingAdapter`: wraps EXISTING preparation/tuning/training/scoring stages. Accepts selected columns, baseline name, split, seed, output path. Evaluation labels must not reach training. Fresh model each run. Returns prediction scores, native model handles/save paths, selected iteration, fit times, gain/split importance and native metrics. Handle multiple models/folds without incorrectly calling a single Booster API on an ensemble.
- `ExperimentRunner`: resolve feature columns; validate data contract; execute baseline and configured experiments over frozen folds/seeds; retain status/error per run and fail visibly; save outputs incrementally. Default sequential execution. Optional bounded parallelism only when estimated memory fits; limit per-model threads to avoid CPU oversubscription. “Parallel groups” means independent ablation comparisons, not mandatory simultaneous jobs.
- `ExperimentReport`: results, matched baseline deltas, per-query metrics, segment tables, feature/group importances, diagnostic tables, plots and a cautious keep/inconclusive/drop-candidate summary. Make it usable from other notebooks.

## V7 feature definitions and tags

Register all candidates, but activate only non-duplicate ones after checking the existing feature inventory. These are candidate inputs, called FEATURES; Recall@5/NDCG@5 are evaluation METRICS.

### H1 — customer × snapshot, pre-S history

- `V7_H1_n_purchase_dates`: distinct valid recorded purchase dates.
- `V7_H1_policies_per_purchase_date`: policy count / date count.
- `V7_H1_multi_policy_date_share`: dates with >=2 policies / all dates.
- `V7_H1_same_product_multi_date_share`: dates with >=2 policies and exactly one product4 / all dates.
- `V7_H1_multi_product_date_share`: dates with >=2 product4 / all dates.
- `V7_H1_single_date_bundle_flag`: exactly one recorded date and >=2 policies. Tags H1 AND H5; one physical column.
- Never use export-time `NB_POLICIES_HELD`. Compute counts before S. Label source date precision limitation.

### H2 — customer × snapshot, first acquisition determined from pre-S history

- `V7_H2_last_occasion_type`: first observed date, new-only, repeat-only, mixed. A product is new on its first observed customer-product4 date. Multiple same-product policies on that first date are all new; repeat means acquired on an EARLIER date. No arbitrary within-date ordering.
- `V7_H2_days_since_last_new_product`: S minus latest customer-product4 first acquisition before S. Different from days since ANY policy purchase.
- `V7_H2_new_only_date_share`, `...repeat_only_date_share`, `...mixed_date_share`: proportions of occasions AFTER the customer's first observed date. Preserve missing when no later occasions; do not invent a zero-rate history.
- Optional counts corresponding to those shares; do not add all redundant counts blindly. Explicitly compare last-occasion type against tenure/recency before claiming new signal.

### H3 — candidate × customer × snapshot

- `V7_H3_age_product_share_90d`, `...channel_product_share_90d`, `...age_channel_product_share_90d`: candidate product4's policy share among segment buyers in `[S-90,S)`. Use customer age at S for lookup, historical age at each event for historical counts. Age from validated owner DOB, not export-time age. Record which age definition the original pipeline used.
- Smooth sparse segments towards pre-S global product share: `(segment_product_count + alpha*global_share)/(segment_count+alpha)`, configurable alpha fixed/tuned inside training only. Include support counts if needed; use a documented fallback for unseen segments.
- `V7_H3_channel_missing_flag`: raw CHANNEL missing; do not silently hide missingness through cnl_a fallback. Deterministic selection of customer channel from pre-S history; resolve conflicting channels on the last date explicitly.
- These overlap existing V7 segment-mix features. Treat window changes/smoothing/missingness as replacements when equivalent columns exist; compare additive and replacement experiments separately.

### H4 — candidate × customer × snapshot, prioritise transition recency

- Existing popularity_90d and historical popularity stay in the baseline exactly as they are.
- `V7_H4_recent_transition_conf_max`, `...mean`, `...support_max`, `...missing_flag`: for each product A owned before S and candidate B, count distinct customers where first_A < first_B and first_B is in `[S-1095,S)`. Confidence uses count / distinct owners of A before S, matching the hypothesis notebook. Aggregate over customer's owned A. Record support and apply a configurable support threshold. These are scores, not calibrated probabilities.
- Optional time-decay replacement: weight first_B events by age with a fixed/tuned half-life, estimated only before S. Do not claim the numerator-only window makes a fixed-horizon transition probability.
- `V7_H4_sales_velocity_ratio`: daily sales rate in last 90 days versus preceding 275 days, with documented smoothing. First check whether family momentum/product momentum already duplicates this.
- No recorded recent sales does not establish discontinuation. A feature constant under the existing candidate filter adds nothing; report it and exclude explicitly rather than changing candidates.
- Do not materialise all product-pair/customer Cartesian combinations; use cached first-acquisition tables and restrict joins to observed pairs/candidates.

### H5 — customer × snapshot, exploratory

- Reuse shared `V7_H1_single_date_bundle_flag` with H5 tag.
- `V7_H5_tenure_days`: days since first OBSERVED purchase; `V7_H5_new_customer_365d_flag`: first observed purchase in `[S-365,S)`. Skip exact baseline equivalents.
- Optional `V7_H5_behaviour_group` using the four notebook definitions, disabled initially. Test its incremental value AFTER simple tenure, bundle and H2 inputs. H5 is not an independent clean confirmation of H1/H2.

## Notebook organisation

1. Imports and ONE editable config cell: paths, verified baseline manifests, snapshots/splits, seeds, selected groups, explicit features to include/drop, cache/report paths, support/smoothing, max_parallel_runs=1.
2. Integration audit + feature inventory. Show exact baseline membership and proposed feature overlap before building.
3. Load/build frozen queries, candidates, labels and training negatives through existing pipeline functions. Validate the split/cutoff plan; fingerprint inputs.
4. Build/cache V7 blocks only for selected experiments, one snapshot at a time. Merge safely. Show training-only missingness, cardinality, constants, exact duplicates and sampled high correlations vs baseline. Correlation/importance alone is NOT a reason to keep/drop a feature.
5. Display resolved experiment feature sets and deltas. Initial matrix: V1 baseline, V6 baseline; each baseline + H1, +H2, +H3, +H4, +H5. Allow a smaller selected matrix for quick runs. After individual screening, add H1+H4 etc, and all-minus-one-group ablations for promising combinations. No automatic exhaustive power set.
6. Run; show progress including experiment, split, seed, runtime and errors. Persist models/configs/results, with no overwrites of existing run directories. Resume only with matching manifests.
7. Tables/charts and plain-English interpretation; reusable imports should allow identical experiments from another notebook.

Desired configuration interface (adapt names to our repository):

```python
BASELINES = {"V1": V1_FEATURES, "V6": V6_FEATURES}  # verified exact sets
EXPERIMENTS = make_experiments(baselines=("V1", "V6"), groups=("H1", "H4"))
EXPERIMENTS += [
    ExperimentSpec("V6_H1_H4", "V6", add_tags=("H1", "H4")),
    ExperimentSpec("V6_last_new_only", "V6",
                   add_features=("V7_H2_days_since_last_new_product",)),
]
report = runner.run(EXPERIMENTS, frozen_splits)
display(report.results)
display(report.by_segment("tenure_band"))
report.plot()
```

## Evaluation and interpretation

Preserve original pipeline metrics with their original names/definitions. Add clearly labelled common comparison metrics if needed:

- Primary Recall@5 and NDCG@5; secondary HitRate@5 and Precision@5. Same ranking and candidate universe for every experiment. Tie-break deterministically by product ID.
- Explicit denominators: for each outcome, macro Recall/NDCG/Hit over queries with >=1 relevant candidate; zero-positive queries reported separately, not silently dropped. Precision over all eligible queries with denominator 5, even if fewer than five candidates. Include query count, positive-query count, empty/short-candidate count, positives inside/outside candidates and candidate recall ceiling. If existing definitions differ, show BOTH labelled definitions.
- Compute any, same-family and new-family outcomes on the SAME full top-five list. Do not filter candidates by future outcome or rerank families separately. Family known before S determines classification. A query can contribute to both outcome types.
- Slice by snapshot, pre-S tenure/recency, age/channel, and behaviour group where useful; show denominators and flag small cells. Report pooled results without hiding poor periods.
- Absolute metric difference, percentage-point difference where appropriate, and relative lift % versus matching baseline/fold/seed. If baseline=0, relative lift undefined, not infinity.
- Paired customer-cluster bootstrap for shortlisted runs; preserve repeated snapshots of the same customer within a cluster. State whether estimand is customer-weighted or query-weighted and match the reported point estimate. Seeds/folds dispersion is separate from this CI. Many experiments on one validation set need an untouched final holdout confirmation.
- Gain importance = total reduction in training objective at splits using a feature; split importance = split count. Both can be misleading with correlated features. Extract correct model feature order and best iteration; show raw gain and within-model gain share. Never interpret gain share as validation lift. Aggregate by primary ownership group to avoid double-counting shared tags; list overlapping tags separately. For multiple models show model/fold-level values and transparent normalisation.
- Optional group permutation on held-out candidates for shortlisted experiments, preserving feature grain (customer features permuted as blocks across customers within snapshot, not independent candidate rows); expensive, off by default. Retrained group ablation is the main incremental-value check.
- Table outputs: feature_inventory, resolved_experiments, feature_quality, duplicate_features, correlations, run_details, metrics_by_run, matched_deltas, metrics_by_segment, importance_by_feature, importance_by_group, shortlisted_bootstrap, failures, manifests.
- Charts: Recall@5 and NDCG@5 comparison bars, delta-vs-baseline bars with bootstrap CIs when available, metric vs snapshot lines, top-20 gain shares, group gain shares, outcome/segment delta heatmap. Clearly distinguish seed variation from bootstrap intervals.
- Save CSV/Parquet plus PNGs locally under the approved project output directory. Keep customer-level predictions/keys in the approved work environment. Use JSON config manifests with feature lists, data fingerprints, windows, split plan, seeds, parameters, package versions and code revision. Use safe model persistence appropriate to the existing pipeline.

## Definition of done

The notebook is runnable top-to-bottom after setting real paths/config, imports helpers from other notebooks, recreates both baselines, and lets me add an experiment by editing a few config lines. Run meaningful tests for date boundaries, future-event invariance, same-date repeats, key uniqueness, join row preservation, exact feature selection, family evaluation on unfiltered rankings, known ranking examples, matched baseline deltas and cache invalidation. Run a small smoke test with the real adapter before expensive training if data is available. Otherwise run synthetic tests and clearly state what was not run. Report actual paths changed, baseline mapping, tests passed and any unresolved integration limitation.
