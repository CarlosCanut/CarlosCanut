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
    result = []
    for baseline in baselines:
        result.append(ExperimentSpec(f"{baseline}_baseline", baseline))
        result.extend(ExperimentSpec(f"{baseline}_plus_{g}", baseline, (g,)) for g in groups)
    return result


@dataclass
class ModelSplit:
    name: str
    train: pd.DataFrame
    early_stop: pd.DataFrame
    evaluation: pd.DataFrame
    queries: pd.DataFrame
    manifest: dict[str, Any]
    # Train/early_stop/evaluation contain KEY + features + y. Evaluation also
    # has label_family: same_family, new_family for y=1; none for negatives.
    # queries contains ALL eligible query keys, including zero-candidate queries.
    # Optional segment columns go here, using ONLY information before snapshot.
    # manifest records data version, snapshots, label horizon, cutoff, fixed
    # candidate/negative policy, original params, preprocessing and split rules.


@dataclass
class FittedModel:
    predict_scores: Callable[[pd.DataFrame], np.ndarray]
    importance: pd.DataFrame  # feature, gain, split_count; empty if unsupported
    metadata: dict[str, Any] = field(default_factory=dict)


def lightgbm_result(model) -> FittedModel:
    """Wrap an already-fitted Booster or sklearn-style binary LGBM model.

    Call this INSIDE your adapter after the unchanged original training stages.
    For multiclass/one-model-per-product/ensembles write a matching adapter.
    """
    booster = getattr(model, "booster_", model)
    best = getattr(booster, "best_iteration", None)
    iteration = best if best and best > 0 else None
    importance = pd.DataFrame({
        "feature": booster.feature_name(),
        "gain": booster.feature_importance(importance_type="gain", iteration=iteration),
        "split_count": booster.feature_importance(importance_type="split", iteration=iteration),
    })
    return FittedModel(
        lambda x: np.asarray(booster.predict(x, num_iteration=iteration)),
        importance, {"best_iteration": iteration},
    )


def attach_block(candidates: pd.DataFrame, block: pd.DataFrame, keys: list[str]):
    """Only a validated many-to-one LEFT join; never silently lose candidate rows."""
    if block.duplicated(keys).any() or block[keys].isna().any().any():
        raise ValueError("Feature block has duplicate or NULL keys")
    overlap = (set(block) & set(candidates)) - set(keys)
    if overlap:
        raise ValueError(f"Feature overwrite attempted: {overlap}")
    # Explicit index restoration preserves original row ordering/index.
    index = candidates.index.copy()
    out = candidates.merge(block, on=keys, how="left", validate="many_to_one", sort=False)
    if len(out) != len(candidates):
        raise AssertionError("Join changed row count")
    out.index = index
    return out


def feature_diagnostics(train: pd.DataFrame, columns: list[str], sample_n=100_000):
    """Training-only summary plus high correlations. Correlation != usefulness."""
    x = train.loc[:, columns].sample(n=min(sample_n, len(train)), random_state=42)
    quality = pd.DataFrame({"feature": columns,
        "missing_pct": [100 * x[c].isna().mean() for c in columns],
        "unique_values": [x[c].nunique(dropna=True) for c in columns]})
    quality["constant_or_empty"] = quality.unique_values.le(1)
    numeric = x.select_dtypes(include="number")
    corr = numeric.corr(method="spearman")
    pairs = []
    for i, a in enumerate(corr.columns):
        for b in corr.columns[i + 1:]:
            value = corr.loc[a, b]
            if pd.notna(value) and abs(value) >= .95:
                pairs.append({"feature_a": a, "feature_b": b, "spearman": value})
    return quality, pd.DataFrame(pairs, columns=["feature_a", "feature_b", "spearman"])


def ranking_metrics(predictions: pd.DataFrame, queries: pd.DataFrame, k=5):
    """Reference macro query metrics on the FULL fixed candidate ranking.

    recall/NDCG/hit: queries with >=1 relevant candidate for that outcome only.
    precision: all queries, fixed denominator k (unfilled slots count as misses).
    For same/new-family, do NOT rerank or filter the recommendation list.
    Production adapter must also emit the existing pipeline metrics unchanged.
    """
    if k != 5:
        raise ValueError("This sample's report column names fix k=5")
    if queries.duplicated(QUERY).any() or queries[QUERY].isna().any().any():
        raise ValueError("Query roster must be unique and non-null")
    p = predictions.copy()
    if p.duplicated(KEY).any() or p[KEY].isna().any().any():
        raise ValueError("Duplicate or NULL candidate keys")
    if not p.y.isin([0, 1]).all() or not np.isfinite(p.score.to_numpy()).all():
        raise ValueError("Invalid labels or scores")
    if not p.loc[p.y.eq(1), "label_family"].isin(["same_family", "new_family"]).all():
        raise ValueError("Positive labels require their pre-snapshot family classification")
    roster = pd.MultiIndex.from_frame(queries[QUERY])
    if not pd.MultiIndex.from_frame(p[QUERY]).isin(roster).all():
        raise ValueError("Prediction query absent from eligible roster")
    p["_tie"] = p.product4.astype(str)
    p = p.sort_values(QUERY + ["score", "_tie"], ascending=[True, True, False, True])
    p["_rank"] = p.groupby(QUERY, sort=False).cumcount() + 1
    p["_discount"] = 1 / np.log2(p._rank + 1)
    sizes = p.groupby(QUERY).size().reindex(roster, fill_value=0).to_numpy()
    outputs = []
    for outcome in ("any", "same_family", "new_family"):
        relevant = p.y.eq(1)
        if outcome != "any":
            relevant &= p.label_family.eq(outcome)
        p["_relevant"] = relevant.astype(int)
        p["_hit"] = (relevant & p._rank.le(k)).astype(int)
        p["_dcg"] = p._hit * p._discount
        agg = p.groupby(QUERY)[["_relevant", "_hit", "_dcg"]].sum().reindex(roster, fill_value=0)
        n = agg._relevant.to_numpy()
        hit = agg._hit.to_numpy()
        ideal_lookup = np.r_[0., np.cumsum(1 / np.log2(np.arange(1, k + 1) + 1))]
        ideal = ideal_lookup[np.minimum(n.astype(int), k)]
        q = queries.copy().reset_index(drop=True)
        q["outcome"] = outcome
        q["n_candidates"] = sizes
        q["n_relevant"] = n
        q["recall@5"] = np.divide(hit, n, out=np.full(len(n), np.nan), where=n > 0)
        q["ndcg@5"] = np.divide(agg._dcg.to_numpy(), ideal, out=np.full(len(n), np.nan), where=ideal > 0)
        q["hit_rate@5"] = np.where(n > 0, (hit > 0).astype(float), np.nan)
        q["precision@5"] = hit / k
        outputs.append(q)
    return pd.concat(outputs, ignore_index=True)


def summarize_queries(query_metrics: pd.DataFrame, segment=None):
    keys = ["experiment", "baseline", "split", "seed", "outcome"]
    if segment:
        keys += [segment]
    g = query_metrics.groupby(keys, dropna=False, observed=True)
    counts = g.agg(n_queries=("customer_id", "size"),
                   n_positive_queries=("n_relevant", lambda s: int(s.gt(0).sum())),
                   n_zero_candidate_queries=("n_candidates", lambda s: int(s.eq(0).sum())))
    return counts.join(g[METRICS].mean()).reset_index()


def add_baseline_deltas(summary: pd.DataFrame):
    """Compare matching baseline, split, seed, outcome (never unrelated runs)."""
    keys = ["baseline", "split", "seed", "outcome"]
    extras = [c for c in summary if c not in keys + ["experiment"] + METRICS
              and not c.startswith("n_")]
    keys += extras
    is_base = summary.experiment.eq(summary.baseline + "_baseline")
    base = summary.loc[is_base, keys + METRICS].rename(columns={m: f"base_{m}" for m in METRICS})
    out = summary.merge(base, on=keys, how="left", validate="many_to_one")
    for m in METRICS:
        out[f"delta_{m}"] = out[m] - out[f"base_{m}"]
        out[f"relative_lift_pct_{m}"] = 100 * out[f"delta_{m}"] / out[f"base_{m}"].replace(0, np.nan)
    return out


def paired_customer_bootstrap(query_metrics, experiment, baseline_experiment,
                              metric="ndcg@5", outcome="any", n_boot=1000, seed=42):
    """Cluster by customer across snapshots/seeds; equal customer weight.

    This CI describes mean customer-averaged paired delta, not independent rows
    and not seed-to-seed uncertainty. Call on a prespecified evaluation scope.
    """
    keys = QUERY + ["split", "seed", "outcome"]
    a = query_metrics.loc[(query_metrics.experiment == experiment) & (query_metrics.outcome == outcome)]
    b = query_metrics.loc[(query_metrics.experiment == baseline_experiment) & (query_metrics.outcome == outcome)]
    joined = a[keys + [metric]].merge(b[keys + [metric]], on=keys, suffixes=("_new", "_base"),
                                    validate="one_to_one", how="outer", indicator=True)
    if not joined._merge.eq("both").all():
        raise ValueError("Cannot bootstrap unmatched evaluation rows")
    joined["delta"] = joined[f"{metric}_new"] - joined[f"{metric}_base"]
    values = joined.groupby("customer_id").delta.mean().dropna().to_numpy()
    if not len(values):
        return {"delta": np.nan, "low": np.nan, "high": np.nan, "n_customers": 0}
    rng = np.random.default_rng(seed)
    # O(N) temporary memory, not a bootstrap-by-customer matrix.
    samples = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)]
    low, high = np.quantile(samples, [.025, .975])
    return {"delta": values.mean(), "low": low, "high": high, "n_customers": len(values)}


class ExperimentRunner:
    def __init__(self, registry: FeatureRegistry, fit_fn: Callable,
                 output_dir: str | Path, seeds=(42,)):
        self.registry, self.fit_fn = registry, fit_fn
        self.output_dir, self.seeds = Path(output_dir), tuple(seeds)

    def run(self, experiments: list[ExperimentSpec], splits: list[ModelSplit]):
        if len({e.name for e in experiments}) != len(experiments):
            raise ValueError("Experiment names must be unique")
        if len({s.name for s in splits}) != len(splits) or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Split names and seeds must be unique")
        resolved = {e.name: self.registry.resolve(e) for e in experiments}
        for baseline in {e.baseline for e in experiments}:
            ref = [e for e in experiments if e.name == f"{baseline}_baseline"]
            if len(ref) != 1 or resolved[ref[0].name] != list(self.registry.baselines[baseline]):
                raise ValueError(f"Exact {baseline}_baseline must be included")
        # Baselines V1 and V6 can intentionally be identical; fail on accidental
        # duplicate feature sets WITHIN a baseline (e.g. H1/H5 overlap).
        for baseline in {e.baseline for e in experiments}:
            sets = [tuple(sorted(resolved[e.name])) for e in experiments if e.baseline == baseline]
            if len(set(sets)) != len(sets):
                raise ValueError(f"Duplicate feature sets under {baseline}")
        for split in splits:
            for frame in (split.train, split.early_stop, split.evaluation):
                if frame.empty or frame.duplicated(KEY).any():
                    raise ValueError("Split frames must be nonempty with unique candidate keys")
                if not frame.y.isin([0, 1]).all():
                    raise ValueError("Binary target required by this sample adapter contract")
                missing = set(sum(resolved.values(), [])) - set(frame)
                if missing:
                    raise ValueError(f"Missing selected features: {missing}")
            # Allow repeated customers over time but no overlapping queries.
            query_sets = [set(map(tuple, f[QUERY].drop_duplicates().to_numpy()))
                          for f in (split.train, split.early_stop, split.evaluation)]
            if any(query_sets[i] & query_sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
                raise ValueError("Train / early-stop / evaluation query leakage")
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.registry.table().to_csv(self.output_dir / "feature_registry.csv", index=False)
        all_queries, all_importance, runs = [], [], []
        for split in splits:
            for experiment in experiments:
                columns = resolved[experiment.name]
                for seed in self.seeds:
                    if not re.fullmatch(r"[A-Za-z0-9_-]+", experiment.name + split.name):
                        raise ValueError("Use simple experiment/split names")
                    run_dir = self.output_dir / f"{experiment.name}__{split.name}__{seed}"
                    run_dir.mkdir()
                    manifest = {"experiment": asdict(experiment), "columns": columns,
                                "seed": seed, "split": split.name, "data": split.manifest}
                    manifest["config_hash"] = hashlib.sha256(json.dumps(manifest, sort_keys=True,
                                                                  default=str).encode()).hexdigest()
                    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
                    start = time.perf_counter()
                    try:
                        # Fit callback MUST NOT see evaluation. It receives copies
                        # to prevent accidental cross-experiment mutation.
                        fitted = self.fit_fn(split.train.copy(), split.early_stop.copy(),
                                             columns.copy(), seed, run_dir, baseline_name=experiment.baseline)
                        fit_seconds = time.perf_counter() - start
                        score_start = time.perf_counter()
                        scores = np.asarray(fitted.predict_scores(split.evaluation[columns].copy()))
                        if scores.shape != (len(split.evaluation),):
                            raise ValueError("Adapter must return one score per candidate row")
                        pred = split.evaluation[KEY + ["y", "label_family"]].copy()
                        pred["score"] = scores
                        q = ranking_metrics(pred, split.queries)
                        for key, value in {"experiment": experiment.name, "baseline": experiment.baseline,
                                           "split": split.name, "seed": seed}.items():
                            q[key] = value
                        q.to_csv(run_dir / "query_metrics.csv", index=False)
                        # Production should write predictions as Parquet if approved locally.
                        all_queries.append(q)
                        imp = fitted.importance.copy()
                        if not imp.empty:
                            if set(imp.feature) != set(columns) or imp.feature.duplicated().any():
                                raise ValueError("Importance must match all selected features")
                            imp["gain_share"] = imp.gain / imp.gain.sum() if imp.gain.sum() else 0.
                            imp["version"] = imp.feature.map(lambda n: self.registry.specs[n].version)
                            # One ownership group prevents double-counting shared H1/H5 features.
                            imp["owner_group"] = imp.feature.map(lambda n: (self.registry.specs[n].hypotheses or ("baseline",))[0])
                            imp["tags"] = imp.feature.map(lambda n: ",".join(self.registry.specs[n].hypotheses))
                            imp["experiment"], imp["split"], imp["seed"] = experiment.name, split.name, seed
                            all_importance.append(imp)
                            imp.to_csv(run_dir / "importance.csv", index=False)
                        runs.append({"experiment": experiment.name, "baseline": experiment.baseline,
                                     "split": split.name, "seed": seed, "status": "ok",
                                     "n_features": len(columns), "fit_seconds": fit_seconds,
                                     "score_eval_seconds": time.perf_counter() - score_start,
                                     **fitted.metadata})
                    except Exception as exc:
                        (run_dir / "failure.json").write_text(json.dumps({"error": repr(exc)}))
                        raise  # fail loudly; never compare silently incomplete experiments
        query_metrics = pd.concat(all_queries, ignore_index=True)
        importance = pd.concat(all_importance, ignore_index=True) if all_importance else pd.DataFrame()
        summary = add_baseline_deltas(summarize_queries(query_metrics))
        run_table = pd.DataFrame(runs)
        for name, table in {"results": summary, "run_details": run_table,
                            "feature_importance": importance}.items():
            table.to_csv(self.output_dir / f"{name}.csv", index=False)
        return ExperimentReport(summary, query_metrics, importance, run_table, self.output_dir)


@dataclass
class ExperimentReport:
    results: pd.DataFrame
    query_metrics: pd.DataFrame
    importance: pd.DataFrame
    runs: pd.DataFrame
    output_dir: Path

    def by_segment(self, column):
        table = add_baseline_deltas(summarize_queries(self.query_metrics, column))
        table.to_csv(self.output_dir / f"segment_{column}.csv", index=False)
        return table

    def feature_group_importance(self):
        if self.importance.empty:
            return pd.DataFrame()
        return self.importance.groupby(["experiment", "split", "seed", "owner_group"], as_index=False)[["gain", "gain_share"]].sum()

    def plot(self):
        import matplotlib.pyplot as plt
        # Keep each split separate. Averaging seeds is OK but is NOT a CI.
        for split, rows in self.results[self.results.outcome.eq("any")].groupby("split"):
            values = rows.groupby("experiment")["delta_ndcg@5"].mean().sort_values()
            fig, ax = plt.subplots(figsize=(10, max(3, len(values) * .35)))
            values.plot.barh(ax=ax)
            ax.axvline(0, color="black", linewidth=.7)
            ax.set(xlabel="NDCG@5 difference from matching baseline (mean over seeds)", title=split)
            fig.tight_layout()
            fig.savefig(self.output_dir / f"delta_ndcg_{split}.png", dpi=150)
            plt.close(fig)
        if not self.importance.empty:
            for (experiment, split), rows in self.importance.groupby(["experiment", "split"]):
                values = rows.groupby("feature").gain_share.mean().nlargest(20).sort_values()
                fig, ax = plt.subplots(figsize=(10, 6))
                values.plot.barh(ax=ax)
                ax.set(xlabel="Share of training split gain (not validation improvement)", title=f"{experiment} / {split}")
                fig.tight_layout()
                fig.savefig(self.output_dir / f"importance_{experiment}_{split}.png", dpi=150)
                plt.close(fig)
