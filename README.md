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
    for code, label in [(1, "new_only"), (2, "repeat_only"), (3, "mixed")]:
        # Undefined if no later occasion: preserve NaN instead of inventing a rate.
        out[f"V7_H2_{label}_date_share"] = shares[code]
    out["V7_H5_tenure_days"] = (s - agg.first_date).dt.days
    out["V7_H5_new_customer_365d_flag"] = agg.first_date.ge(s - pd.Timedelta(days=365)).reindex(out.index, fill_value=False).astype(int)
    out["snapshot"] = s
    return out.reset_index()


def build_segment_features(events, snapshot, candidates, customer_context, smoothing=50.):
    """H3: small-data reference. Use historical cohort counts, not target labels."""
    s = pd.Timestamp(snapshot)
    h = history_before(events, s)
    h = h[h.purchase_date.ge(s - pd.Timedelta(days=90))].copy()
    base = candidates[KEY].copy()
    context = customer_context.copy()
    if context.duplicated(QUERY).any():
        raise ValueError("Duplicate customer context")
    base = base.merge(context[QUERY + ["age_band", "channel"]], on=QUERY,
                      how="left", validate="many_to_one")
    for table in (h, base):
        table["age_band"] = table.age_band.fillna("unk")
        table["channel"] = table.channel.fillna("(missing CHANNEL)")
    prior = h.groupby("product4").size() / max(len(h), 1)
    base["_prior"] = base.product4.map(prior).fillna(0.)
    definitions = [(["age_band"], "age"), (["channel"], "channel"),
                   (["age_band", "channel"], "age_channel")]
    for dims, prefix in definitions:
        counts = h.groupby(dims + ["product4"]).size().rename("_count").reset_index()
        totals = h.groupby(dims).size().rename("_total").reset_index()
        base = base.merge(counts, on=dims + ["product4"], how="left", validate="many_to_one")
        base = base.merge(totals, on=dims, how="left", validate="many_to_one")
        base[f"V7_H3_{prefix}_product_share_90d"] = (
            base._count.fillna(0) + smoothing * base._prior) / (base._total.fillna(0) + smoothing)
        base = base.drop(columns=["_count", "_total"])
    base["V7_H3_channel_missing_flag"] = base.channel.eq("(missing CHANNEL)").astype(int)
    return base[KEY + [c for c in base if c.startswith("V7_")]]


def build_recent_features(events, snapshot, candidates, min_support=30):
    """H4 reference: recent B acquisition / all owners of A before S.

    This is a feature score, NOT a calibrated probability. Uses chronological
    first acquisitions only (first_A < first_B), never same-date ordering.
    Materializing first-acquisition pairs here is for SMALL reference inputs.
    """
    s = pd.Timestamp(snapshot)
    h = history_before(events, s)
    first = h.groupby(["customer_id", "product4"]).purchase_date.min().reset_index()
    a = first.rename(columns={"product4": "a", "purchase_date": "a_date"})
    b = first.rename(columns={"product4": "b", "purchase_date": "b_date"})
    b = b[b.b_date.ge(s - pd.Timedelta(days=1095))]
    pairs = a.merge(b, on="customer_id")
    pairs = pairs[pairs.a_date.lt(pairs.b_date)]
    pair_counts = pairs.groupby(["a", "b"]).customer_id.nunique().rename("support").reset_index()
    owners = a.groupby("a").customer_id.nunique()
    pair_counts = pair_counts[pair_counts.support.ge(min_support)].copy()
    pair_counts["confidence"] = pair_counts.support / pair_counts.a.map(owners)
    # Only join candidate rows to products actually owned by their customer.
    owned = candidates[KEY].merge(a[["customer_id", "a"]], on="customer_id", how="left")
    matched = owned.merge(pair_counts, left_on=["a", "product4"], right_on=["a", "b"], how="left")
    stats = matched.groupby(KEY).agg(
        V7_H4_recent_transition_conf_max=("confidence", "max"),
        V7_H4_recent_transition_conf_mean=("confidence", "mean"),
        V7_H4_recent_transition_support_max=("support", "max")).reset_index()
    out = candidates[KEY].merge(stats, on=KEY, how="left", validate="one_to_one")
    out["V7_H4_recent_transition_missing_flag"] = out.V7_H4_recent_transition_conf_max.isna().astype(int)
    h90 = h[h.purchase_date.ge(s - pd.Timedelta(days=90))].groupby("product4").size()
    prev = h[h.purchase_date.ge(s - pd.Timedelta(days=365)) & h.purchase_date.lt(s - pd.Timedelta(days=90))].groupby("product4").size()
    out["V7_H4_sales_velocity_ratio"] = ((out.product4.map(h90).fillna(0) + 1) / 90) / ((out.product4.map(prev).fillna(0) + 1) / 275)
    return out
