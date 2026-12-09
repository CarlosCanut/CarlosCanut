
* 🌍  Valencia, Spain
* 🖥️  LinkedIn [Carlos Canut](http://www.linkedin.com/in/carlos-canut-06b322181)
* ✉️  You can contact me at [canutdominguez@gmail.com](mailto:canutdominguez@gmail.com)
# Task: build a reusable V7 feature experiment notebook around our existing training pipeline



experiment_helpers.py

"""Reference experiment harness; wire fit_fn to the EXISTING training stages.

No production estimator, split, negative sampler, or baseline is silently chosen.
The frames here are customer-candidate MODEL tables, not the 27M-row source.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Any
import hashlib
import json
import re
import time

import numpy as np
import pandas as pd

KEY = ["snapshot", "customer_id", "product4"]
QUERY = ["snapshot", "customer_id"]
METRICS = ["recall@5", "ndcg@5", "hit_rate@5", "precision@5"]


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    version: str
    hypotheses: tuple[str, ...] = ()
    grain: str = "customer_snapshot"
    definition: str = ""
    missing_policy: str = "keep NaN; fit preprocessing on training only"
    existing_equivalent: str = ""


class FeatureRegistry:
    def __init__(self):
        self.specs: dict[str, FeatureSpec] = {}
        self.baselines: dict[str, tuple[str, ...]] = {}

    def add(self, spec: FeatureSpec):
        if spec.name in self.specs:
            raise ValueError(f"Already registered: {spec.name}")
        if spec.version == "V7" and not spec.name.startswith("V7_"):
            raise ValueError("New features must start with V7_")
        forbidden = set(KEY + ["y", "score", "label_family", "outcome", "split"])
        if spec.name in forbidden:
            raise ValueError(f"Metadata/target cannot be a feature: {spec.name}")
        self.specs[spec.name] = spec
        return self

    def baseline(self, name: str, columns: list[str]):
        if name in self.baselines or not columns or len(columns) != len(set(columns)):
            raise ValueError("Baseline must be new, nonempty and duplicate-free")
        for col in columns:
            if col not in self.specs:
                self.add(FeatureSpec(col, "existing", definition="Original pipeline feature"))
            if self.specs[col].version == "V7":
                raise ValueError("Baseline cannot contain new V7 features")
        self.baselines[name] = tuple(columns)
        return self

    def tagged(self, *tags: str) -> list[str]:
        allowed = {h for s in self.specs.values() for h in s.hypotheses}
        if set(tags) - allowed:
            raise ValueError(f"Unknown hypothesis tags: {set(tags) - allowed}")
        return [n for n, s in self.specs.items()
                if s.version == "V7" and set(tags).intersection(s.hypotheses)]

    def resolve(self, experiment: "ExperimentSpec") -> list[str]:
        if experiment.baseline not in self.baselines:
            raise ValueError(f"Unknown baseline: {experiment.baseline}")
        names = list(self.baselines[experiment.baseline])
        names += self.tagged(*experiment.add_tags) + list(experiment.add_features)
        if set(experiment.add_features) - self.specs.keys():
            raise ValueError("An explicitly requested feature is not registered")
        if set(experiment.drop_features) - set(names):
            raise ValueError("Cannot drop a feature absent from this experiment")
        result = list(dict.fromkeys(n for n in names if n not in experiment.drop_features))
        if not result:
            raise ValueError("Empty feature set")
        return result

    def table(self):
        return pd.DataFrame([asdict(s) for s in self.specs.values()])


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    baseline: str
    add_tags: tuple[str, ...] = ()
    add_features: tuple[str, ...] = ()
    drop_features: tuple[str, ...] = ()


def make_experiments(baselines=("V1", "V6"), groups=("H1", "H2", "H3", "H4", "H5")):


feature_builders.py

"""Small-data reference implementations of V7 blocks.

For the full 27M-row source, port these aggregations to the existing DuckDB/Spark
workflow and cache reduced blocks in Parquet. Do not load the whole source into
pandas or create a full customer x historical product Cartesian product.

Input events: customer_id, policy_id, purchase_date, product4, product2,
age_band, channel. age_band is at that event; channel is the recorded CHANNEL.
Input customer_context: snapshot, customer_id, age_band, channel at S, computed
only from history before S (age from validated DOB). Input candidates has KEY.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from experiment_helpers import FeatureSpec, KEY, QUERY


DEFINITIONS = {
 "V7_H1_n_purchase_dates": (("H1",), "Number of distinct recorded purchase dates before S"),
 "V7_H1_policies_per_purchase_date": (("H1",), "Policy count / distinct recorded dates before S"),
 "V7_H1_multi_policy_date_share": (("H1",), "Fraction of recorded dates with >=2 policies"),
 "V7_H1_same_product_multi_date_share": (("H1",), "Fraction of dates with >=2 policies and exactly one product4"),
 "V7_H1_multi_product_date_share": (("H1",), "Fraction of dates with >=2 distinct product4"),
 "V7_H1_single_date_bundle_flag": (("H1", "H5"), "Exactly one date and >=2 policies; shared physical feature"),
 "V7_H2_last_occasion_type": (("H2",), "0 first date, 1 new-only, 2 repeat-only, 3 mixed; -1 no history"),
 "V7_H2_days_since_last_new_product": (("H2",), "S minus latest first-observed product4 acquisition date"),
 "V7_H2_new_only_date_share": (("H2",), "New-only dates / dates AFTER customer's first observed date"),
 "V7_H2_repeat_only_date_share": (("H2",), "Repeat-only dates / dates AFTER customer's first observed date"),
 "V7_H2_mixed_date_share": (("H2",), "Mixed dates / dates AFTER customer's first observed date"),
 "V7_H3_age_product_share_90d": (("H3",), "Smoothed recent product4 policy share within age band"),
 "V7_H3_channel_product_share_90d": (("H3",), "Smoothed recent product4 policy share within recorded channel"),
 "V7_H3_age_channel_product_share_90d": (("H3",), "Smoothed recent product4 policy share within age x channel"),
 "V7_H3_channel_missing_flag": (("H3",), "Recorded customer CHANNEL unavailable before S"),
 "V7_H4_recent_transition_conf_max": (("H4",), "Max confidence of owned A -> candidate B; B first acquired in [S-1095,S)"),
 "V7_H4_recent_transition_conf_mean": (("H4",), "Mean confidence across supported owned A -> candidate B pairs"),
 "V7_H4_recent_transition_support_max": (("H4",), "Largest recent distinct-customer count among supported owned A -> B pairs"),
 "V7_H4_recent_transition_missing_flag": (("H4",), "No owned A -> candidate B pair meets recent support threshold"),
 "V7_H4_sales_velocity_ratio": (("H4",), "Smoothed daily policy rate in last 90d / rate in preceding 275d"),
 "V7_H5_tenure_days": (("H5",), "S minus first observed purchase date; observed tenure, not true lifetime"),
 "V7_H5_new_customer_365d_flag": (("H5",), "First observed purchase in [S-365,S)"),
}


def register_v7(registry):
    for name, (tags, definition) in DEFINITIONS.items():
        registry.add(FeatureSpec(name, "V7", tags,
            "candidate_snapshot" if tags[0] in ("H3", "H4") else "customer_snapshot",
            definition, existing_equivalent="Audit original V1/V6/V7 inventory before enabling"))
    return registry


def history_before(events, snapshot):
    if events.policy_id.isna().any() or events.policy_id.duplicated().any():
        raise ValueError("Unique non-null policy IDs required; resolve source duplicates explicitly")
    h = events.copy()
    h["purchase_date"] = pd.to_datetime(h.purchase_date, errors="raise")
    h = h[h.purchase_date.lt(pd.Timestamp(snapshot))].copy()
    if h[["customer_id", "product4", "purchase_date"]].isna().any().any():
        raise ValueError("Normalize/filter invalid history according to the existing pipeline first")
    return h


def build_customer_features(events, snapshot, customer_ids):
    """One row per requested customer at S; builds H1/H2/H5 once."""
    s = pd.Timestamp(snapshot)
    h = history_before(events, s)
    first = h.groupby(["customer_id", "product4"]).purchase_date.transform("min")
    h["_new"] = h.purchase_date.eq(first)
    occ = h.groupby(["customer_id", "purchase_date"]).agg(
        n_policies=("policy_id", "size"), n_products=("product4", "nunique"),
        any_new=("_new", "any"), all_new=("_new", "all")).reset_index()
    first_date = occ.groupby("customer_id").purchase_date.transform("min")
    occ["type"] = np.select([occ.purchase_date.eq(first_date), occ.all_new, ~occ.any_new], [0, 1, 2], default=3)
    occ["multi"] = occ.n_policies.ge(2)
    occ["same_product_multi"] = occ.multi & occ.n_products.eq(1)
    occ["multi_product"] = occ.n_products.ge(2)
    agg = occ.groupby("customer_id").agg(n_dates=("purchase_date", "size"),
        n_policies=("n_policies", "sum"), first_date=("purchase_date", "min"),
        multi_share=("multi", "mean"), same_share=("same_product_multi", "mean"),
        different_share=("multi_product", "mean"))
    latest = occ.sort_values("purchase_date").drop_duplicates("customer_id", keep="last").set_index("customer_id")
    new_date = h[h._new].groupby("customer_id").purchase_date.max()
    later = occ[occ.type.ne(0)]
    counts = pd.crosstab(later.customer_id, later.type).reindex(columns=[1, 2, 3], fill_value=0)
    shares = counts.div(counts.sum(axis=1), axis=0)
    out = pd.DataFrame(index=pd.Index(list(customer_ids), name="customer_id"))
    if out.index.has_duplicates or out.index.isna().any():
        raise ValueError("Customer roster must be unique, non-null")
    out["V7_H1_n_purchase_dates"] = agg.n_dates.reindex(out.index).fillna(0)
    out["V7_H1_policies_per_purchase_date"] = agg.n_policies / agg.n_dates
    out["V7_H1_multi_policy_date_share"] = agg.multi_share
    out["V7_H1_same_product_multi_date_share"] = agg.same_share
    out["V7_H1_multi_product_date_share"] = agg.different_share
    out["V7_H1_single_date_bundle_flag"] = (agg.n_dates.eq(1) & agg.n_policies.ge(2)).reindex(out.index, fill_value=False).astype(int)
    out["V7_H2_last_occasion_type"] = latest.type.reindex(out.index).fillna(-1).astype(int)
    out["V7_H2_days_since_last_new_product"] = (s - new_date).dt.days




v7_feature_experiments.ipynb

{
  "cells": [
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "# V7 feature experiments \u2014 integration template\n",
        "\n",
        "Use **AGENT_PROMPT.md** to connect this template to the actual V1/V6 training notebooks.\n",
        "The helpers are executable samples; the production adapter/data wiring below are deliberately explicit.\n",
        "Do not treat synthetic smoke-test outcomes as model findings.\n"
      ],
      "id": "v7-cell-00"
    },
    {
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "outputs": [],
      "source": [
        "from pathlib import Path\n",
        "from datetime import datetime, timezone\n",
        "import pandas as pd\n",
        "from experiment_helpers import (\n",
        "    FeatureRegistry, ExperimentSpec, ModelSplit, FittedModel,\n",
        "    ExperimentRunner, make_experiments, lightgbm_result,\n",
        "    feature_diagnostics, paired_customer_bootstrap,\n",
        ")\n",
        "from feature_builders import register_v7\n"
      ],
      "id": "v7-cell-01"
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 1. Editable configuration\n",
        "\n",
        "Replace the empty baseline lists using the original feature-selection code. V6 may already include V1.\n",
        "Start with one seed; add paired seeds after the smoke run. Independent experiments run sequentially by default.\n"
      ],
      "id": "v7-cell-02"
    },
    {
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "outputs": [],
      "source": [
        "RUN_EXPERIMENTS = False\n",
        "V1_FEATURES = []  # Required: exact original V1 list\n",
        "V6_FEATURES = []  # Required: exact original V6 list (including inherited features)\n",
        "SELECTED_GROUPS = (\"H1\", \"H4\")\n",
        "SEEDS = (42,)\n",
        "OUTPUT_DIR = Path(\"experiment_outputs\") / datetime.now(timezone.utc).strftime(\"v7_%Y%m%dT%H%M%S_%f\")\n",
        "\n",
        "EXPERIMENTS = make_experiments(baselines=(\"V1\", \"V6\"), groups=SELECTED_GROUPS)\n",
        "EXPERIMENTS += [\n",
        "    ExperimentSpec(\"V6_H1_H4\", \"V6\", add_tags=(\"H1\", \"H4\")),\n",
        "    ExperimentSpec(\"V6_last_new_only\", \"V6\",\n",
        "                   add_features=(\"V7_H2_days_since_last_new_product\",)),\n",
        "]\n",
        "# To test a replacement, specify add_features=(...) AND drop_features=(\"real_old_column\",).\n",
        "# Keep the exact baseline experiment in the plan.\n"
      ],
      "id": "v7-cell-03"
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 2. Connect data and feature generation\n",
        "\n",
        "Return ModelSplit objects with frozen train, internal early-stop and outer evaluation frames.\n",
        "Each frame contains snapshot/customer_id/product4, selected features and y.\n",
        "Evaluation also contains label_family (same_family/new_family for positives, none otherwise).\n",
        "Queries contains ALL eligible snapshot/customer_id pairs, including no-candidate queries,\n",
        "and optional pre-snapshot segment fields such as tenure_band/age_band/channel.\n",
        "\n",
        "Build selected feature blocks once per snapshot, cache reduced Parquet, and join safely.\n",
        "Use feature_builders.py as the small-data specification; port aggregation to the existing\n",
        "DuckDB/Spark workflow. NEVER collect the full 27M-row policy source into pandas here.\n",
        "Verify forward-time label windows: the supplied legacy snapshot roles need auditing.\n"
      ],
      "id": "v7-cell-04"
    },
    {
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "outputs": [],
      "source": [
        "def load_frozen_splits(selected_columns):\n",
        "    # Agent integration point: wrap existing data preparation, negative sampling,\n",
        "    # temporal splits and reduced feature-block joins. Return list[ModelSplit].\n",
        "    # Record data/version/cutoff/candidate/negative/split rules in each manifest.\n",
        "    raise NotImplementedError(\"Connect the original pipeline data and cached V7 builders\")\n"
      ],
      "id": "v7-cell-05"
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 3. Connect original training stages\n",
        "\n",
        "Fit only on train/internal early-stop. Keep the existing tuning, model objective,\n",
        "weights, preprocessing and seed policy, with frozen baseline-selected parameters.\n",
        "The callback gets no outer evaluation data. Persist the native trained model in run_dir.\n",
        "For fitted pipelines, predict_scores must include the train-fitted preprocessing.\n"
      ],
      "id": "v7-cell-06"
    },
    {
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "outputs": [],
      "source": [
        "def fit_existing_pipeline(train, early_stop, columns, seed, run_dir, *, baseline_name):\n",
        "    # Agent: call the actual existing training functions, with exactly columns.\n",
        "    # For a single Booster on already-prepared features, the return can be:\n",
        "    #     model = existing_training_stages(...)\n",
        "    #     model.save_model(str(run_dir / \"model.txt\"))\n",
        "    #     return lightgbm_result(model)\n",
        "    # For multiple models/folds, provide the same scoring aggregation as production\n",
        "    # and explicit per-model/normalised importance; do not invent an estimator.\n",
        "    raise NotImplementedError(\"Connect existing V1/V6 training and scoring stages\")\n"
      ],
      "id": "v7-cell-07"
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 4. Inventory and resolved experiment sets\n",
        "\n",
        "Features shared by H1 and H5 appear once. Audit equivalence with existing features before\n",
        "activating groups. The registry refuses unknown names and duplicate experiment sets.\n"
      ],
      "id": "v7-cell-08"
    },
    {
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "outputs": [],
      "source": [
        "if RUN_EXPERIMENTS:\n",
        "    registry = FeatureRegistry().baseline(\"V1\", V1_FEATURES).baseline(\"V6\", V6_FEATURES)\n",
        "    register_v7(registry)\n",
        "    display(registry.table())\n",
        "    resolved = {e.name: registry.resolve(e) for e in EXPERIMENTS}\n",
        "    display(pd.DataFrame([\n",
        "        {\"experiment\": e.name, \"baseline\": e.baseline,\n",
        "         \"n_features\": len(resolved[e.name]), \"features\": resolved[e.name]}\n",
        "        for e in EXPERIMENTS\n",
        "    ]))\n",
        "    selected_columns = list(dict.fromkeys(c for cols in resolved.values() for c in cols))\n",
        "    frozen_splits = load_frozen_splits(selected_columns)\n",
        "else:\n",
        "    print(\"Template ready: connect the three integration areas before setting RUN_EXPERIMENTS=True.\")\n"
      ],
      "id": "v7-cell-09"
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 5. Training-only feature diagnostics\n",
        "\n",
        "Missingness, constants and correlations help spot mistakes/redundancy. They do not prove\n",
        "whether a feature helps validation ranking. Also audit exact equivalence in the full implementation.\n"
      ],
      "id": "v7-cell-10"
    },
    {
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "outputs": [],
      "source": [
        "if RUN_EXPERIMENTS:\n",
        "    for split in frozen_splits:\n",
        "        quality, correlations = feature_diagnostics(split.train, selected_columns)\n",
        "        display(quality)\n",
        "        display(correlations)\n"
      ],
      "id": "v7-cell-11"
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 6. Run independent group comparisons\n",
        "\n",
        "The sample runner saves manifests, per-query results, gain/split importance where supported,\n",
        "run times and result tables. Fresh output directory required. Full production cache/resume\n",
        "and native metrics are specified in AGENT_PROMPT.md.\n"
      ],
      "id": "v7-cell-12"
    },
    {
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "outputs": [],
      "source": [
        "if RUN_EXPERIMENTS:\n",
        "    runner = ExperimentRunner(registry, fit_existing_pipeline, OUTPUT_DIR, seeds=SEEDS)\n",
        "    report = runner.run(EXPERIMENTS, frozen_splits)\n",
        "    display(report.results)\n",
        "    display(report.runs)\n",
        "    display(report.feature_group_importance())\n",
        "    report.plot()\n"
      ],
      "id": "v7-cell-13"
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 7. Segment and paired uncertainty checks\n",
        "\n",
        "Same-family/new-family metrics already appear in report.results. Their recommendation lists\n",
        "are unchanged. For bootstrap, select the intended evaluation split first. The sample CI uses\n",
        "equal customer weighting after averaging repeated snapshots/seeds for that customer.\n"
      ],
      "id": "v7-cell-14"
    },
    {
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "outputs": [],
      "source": [
        "if RUN_EXPERIMENTS:\n",
        "    if \"tenure_band\" in report.query_metrics:\n",
        "        display(report.by_segment(\"tenure_band\"))\n",
        "    evaluation_scope = report.query_metrics[\n",
        "        report.query_metrics[\"split\"].eq(frozen_splits[0].name)\n",
        "    ]\n",
        "    ci = paired_customer_bootstrap(\n",
        "        evaluation_scope, \"V6_plus_H1\", \"V6_baseline\",\n",
        "        metric=\"ndcg@5\", outcome=\"any\", n_boot=1000,\n",
        "    )\n",
        "    display(pd.DataFrame([ci]))\n"
      ],
      "id": "v7-cell-15"
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## Decision\n",
        "\n",
        "Compare paired Recall@5/NDCG@5 changes, consistency across time/seeds, segment regressions,\n",
        "and cost. Training gain alone is not a keep decision. Screen groups individually, then test\n",
        "promising combinations and leave-one-group-out ablations. Confirm the selected configuration\n",
        "on an untouched forward-time holdout. Keep same-family and new-family conclusions separate.\n"
      ],
      "id": "v7-cell-16"
    }
  ],
  "metadata": {
    "kernelspec": {
      "display_name": "Python 3",
      "language": "python",
      "name": "python3"
    },
    "language_info": {
      "name": "python",
      "version": "3"
    }
  },
  "nbformat": 4,
  "nbformat_minor": 5
}
