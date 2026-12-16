{
 "cells": [
  {
   "cell_type": "markdown",
   "id": "step-00",
   "metadata": {},
   "source": [
    "# Product4 · Which five products should we recommend?\n",
    "\n",
    "**One row = one customer, one prediction date and one possible product.** Suppose a customer owns A and can buy B or C. They buy B on 12 January. Here is what we teach the model.\n",
    "\n",
    "| Prediction date | Product | Label | Why |\n",
    "|---|---|---|---|\n",
    "| 1 January | B | 1 | Bought in the next 90 days |\n",
    "| 1 January | C | 0 | No purchase in that window |\n",
    "\n",
    "A is already owned, so it gets no row. A useful model puts B above C.\n",
    "\n",
    "**First run** · Check the path in 1.1 and run from the top. Sections 1–4 prepare the data, 5 compares the original models, 6 tests important features and 7 adds V7.\n",
    "\n",
    "**Next experiment** · Edit `V7_FEATURES` in **8.1** and rerun from there."
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-01",
   "metadata": {},
   "source": [
    "## 1 · Read and clean the policies\n",
    "\n",
    "### 1.1 Open the original Parquet files\n",
    "\n",
    "DuckDB reads the files as a table without changing them. The path below is from the original notebook. If it fails, check `C3600CM` against `C360OCM` in the handoff. The latter uses the letter O.\n",
    "\n",
    "If needed, install the packages once with `%pip install duckdb pandas numpy lightgbm scikit-learn`."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-02",
   "metadata": {},
   "outputs": [],
   "source": [
    "import duckdb\n",
    "import lightgbm as lgb\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "from IPython.display import display\n",
    "\n",
    "con = duckdb.connect()\n",
    "sql = con.sql\n",
    "\n",
    "PARQUET_PATH = (\n",
    "    r\"\\\\fzsys04u\\71800_CCD_C3600CM\"\n",
    "    r\"\\SurrenderAnalysis\\DailyUpdate\"\n",
    "    r\"\\parquet_export\\*.parquet\"\n",
    ")\n",
    "\n",
    "sql(f\"\"\"CREATE OR REPLACE VIEW policies_raw AS\n",
    "        SELECT * FROM read_parquet('{PARQUET_PATH}', union_by_name=true)\"\"\")\n",
    "display(sql(\"SELECT product4, orpoldt, nb_policies_held, policyholder_age_new FROM policies_raw LIMIT 5\").df())\n",
    "# Optional full preview on your machine\n",
    "# display(sql(\"SELECT * FROM policies_raw LIMIT 5\").df().T)"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-03",
   "metadata": {},
   "source": [
    "### 1.2 Give each product an ID and clean each event\n",
    "\n",
    "Skip rows without a product, trim spaces around IDs and make invalid dates missing. Repeat purchases stay. V7 also uses the owner’s birth date (`own_dob`) and sales channel (`CHANNEL`)."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-04",
   "metadata": {},
   "outputs": [],
   "source": [
    "sql(\"\"\"CREATE OR REPLACE TABLE catalog AS\n",
    "SELECT DENSE_RANK() OVER (ORDER BY product4) AS product4_id, product4\n",
    "FROM (SELECT DISTINCT product4 FROM policies_raw WHERE product4 IS NOT NULL)\n",
    "\"\"\")\n",
    "\n",
    "sql(\"\"\"CREATE OR REPLACE TABLE events AS\n",
    "SELECT TRIM(CAST(own_unq_party_id AS VARCHAR)) AS customer_id,\n",
    "       TRIM(CAST(pol_no AS VARCHAR)) AS policy_id,\n",
    "       TRY_CAST(orpoldt AS DATE) AS purchase_date, product4_id,\n",
    "       TRY_CAST(own_dob AS DATE) AS dob,\n",
    "       NULLIF(TRIM(CAST(channel AS VARCHAR)), '') AS channel\n",
    "FROM policies_raw JOIN catalog USING (product4)\n",
    "\"\"\");"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-05",
   "metadata": {},
   "source": [
    "### 1.3 Find the first purchase of each product\n",
    "\n",
    "Three purchases of A give one first date. Here, “owned” means **ever bought**, even if the policy ended.\n",
    "\n",
    "Check the counts below. Undated rows miss the date windows. Blank IDs can combine unrelated customers, so review them before using the results."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-06",
   "metadata": {},
   "outputs": [],
   "source": [
    "sql(\"\"\"CREATE OR REPLACE TABLE first_buy AS\n",
    "SELECT customer_id, product4_id, MIN(purchase_date) AS first_date\n",
    "FROM events GROUP BY customer_id, product4_id\n",
    "\"\"\")\n",
    "\n",
    "display(sql(\"\"\"\n",
    "SELECT (SELECT COUNT(*) FROM policies_raw) AS raw_rows, COUNT(*) AS events,\n",
    "       COUNT(DISTINCT product4_id) AS products,\n",
    "       COUNT(*) FILTER (WHERE purchase_date IS NULL) AS undated,\n",
    "       COUNT(*) FILTER (WHERE customer_id IS NULL OR customer_id = '') AS missing_or_blank_id,\n",
    "       MIN(purchase_date) AS earliest, MAX(purchase_date) AS latest\n",
    "FROM events\n",
    "\"\"\").df())"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-07",
   "metadata": {},
   "source": [
    "## 2 · Decide what to predict\n",
    "\n",
    "### 2.1 Pick the dates\n",
    "\n",
    "A **snapshot** is the day we make a prediction. We learn from training rows and check the rankings on validation rows.\n",
    "\n",
    "The original split trains on **2024 and 2026** and checks **2025**. Keep it for comparison. Since 2026 comes later, these scores cannot tell us how well we will predict a future quarter."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-08",
   "metadata": {},
   "outputs": [],
   "source": [
    "sql(\"\"\"CREATE OR REPLACE TABLE snapshots AS\n",
    "SELECT DATE '2024-01-01' AS source_date, 'train' AS dataset\n",
    "UNION ALL SELECT DATE '2025-01-01', 'valid'\n",
    "UNION ALL SELECT DATE '2026-01-01', 'train'\n",
    "\"\"\");"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-09",
   "metadata": {},
   "source": [
    "### 2.2 Make one row for every product we could recommend\n",
    "\n",
    "1. Pair customers who bought in the past 365 days with products sold in that period.\n",
    "2. Exclude previously bought products. Skip null customer IDs, which the original history join would drop.\n",
    "3. Label the remaining products 1 if first bought from day 0 through day 89, and 0 otherwise.\n",
    "\n",
    "The future purchase supplies the answer. The model never receives the label as an input."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-10",
   "metadata": {},
   "outputs": [],
   "source": [
    "sql(\"\"\"CREATE OR REPLACE TABLE active AS\n",
    "SELECT DISTINCT source_date, dataset, customer_id, product4_id\n",
    "FROM snapshots JOIN events ON purchase_date >= source_date - 365 AND purchase_date < source_date\n",
    "\"\"\")\n",
    "\n",
    "sql(\"\"\"CREATE OR REPLACE TABLE candidates AS\n",
    "WITH customers AS (\n",
    "    SELECT DISTINCT source_date, dataset, customer_id FROM active WHERE customer_id IS NOT NULL\n",
    "),\n",
    "products AS (SELECT DISTINCT source_date, product4_id FROM active)\n",
    "SELECT dataset, source_date, customer_id, product4_id,\n",
    "       CASE WHEN first_date < source_date + 90 THEN 1 ELSE 0 END AS label\n",
    "FROM customers JOIN products USING (source_date)\n",
    "LEFT JOIN first_buy USING (customer_id, product4_id)\n",
    "WHERE first_date IS NULL OR first_date >= source_date\n",
    "\"\"\");"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-11",
   "metadata": {},
   "source": [
    "### 2.3 Keep the rows we need\n",
    "\n",
    "- **Train** · Keep every purchase and roughly 0.5% of non-purchases. The hash selects 50 buckets out of 10,000.\n",
    "- **Validate** · Keep every candidate for customers who bought at least one. We measure ranking quality among those buyers.\n",
    "\n",
    "We select rows early to save memory. Product popularity and transitions still use the full history."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-12",
   "metadata": {},
   "outputs": [],
   "source": [
    "sql(\"\"\"CREATE OR REPLACE TABLE model_rows AS\n",
    "WITH buyers AS (\n",
    "    SELECT DISTINCT source_date, customer_id FROM candidates WHERE dataset = 'valid' AND label = 1\n",
    ")\n",
    "SELECT * FROM candidates\n",
    "WHERE dataset = 'train' AND (label = 1 OR HASH(customer_id, product4_id, source_date) % 10000 < 50)\n",
    "UNION ALL\n",
    "SELECT c.* FROM candidates c JOIN buyers USING (source_date, customer_id)\n",
    "WHERE dataset = 'valid'\n",
    "\"\"\")\n",
    "\n",
    "for table in [\"candidates\", \"model_rows\"]:\n",
    "    display(sql(f\"\"\"\n",
    "        SELECT '{table}' AS stage, source_date, dataset, COUNT(DISTINCT customer_id) AS customers,\n",
    "               COUNT(*) AS row_count, SUM(label) AS purchases\n",
    "        FROM {table} GROUP BY source_date, dataset ORDER BY source_date\n",
    "    \"\"\").df())"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-13",
   "metadata": {},
   "source": [
    "**Check** · The purchase totals should match across both tables. The earlier handoff had 8,314 validation buyers and 525,591 candidate rows after filtering. Your export may differ."
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-14",
   "metadata": {},
   "source": [
    "## 3 · Build V1, the first 12 inputs\n",
    "\n",
    "### 3.1 What has this customer bought?\n",
    "\n",
    "Use every purchase before the snapshot for each selected customer. Count policy rows and different products. **Recency** is days since the latest purchase. **Tenure** is days since the first."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-15",
   "metadata": {},
   "outputs": [],
   "source": [
    "sql(\"\"\"CREATE OR REPLACE TABLE history AS\n",
    "SELECT source_date, e.*\n",
    "FROM (SELECT DISTINCT source_date, customer_id FROM model_rows) m\n",
    "JOIN events e USING (customer_id)\n",
    "WHERE purchase_date < source_date\n",
    "\"\"\")\n",
    "\n",
    "sql(\"\"\"CREATE OR REPLACE TABLE customer_stats AS\n",
    "SELECT source_date, customer_id, COUNT(policy_id) AS customer_events,\n",
    "       COUNT(DISTINCT product4_id) AS owned_products,\n",
    "       source_date - MAX(purchase_date) AS recency_days,\n",
    "       source_date - MIN(purchase_date) AS customer_tenure_days\n",
    "FROM history GROUP BY source_date, customer_id\n",
    "\"\"\");"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-16",
   "metadata": {},
   "source": [
    "### 3.2 What does the export say about the customer?\n",
    "\n",
    "Use each customer’s maximum policy count and average age from the full export, as V1 did. **Possible leakage** means information from the future has slipped in. A later purchase might already affect this count. We test it in section 6."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-17",
   "metadata": {},
   "outputs": [],
   "source": [
    "sql(\"\"\"CREATE OR REPLACE TABLE profiles AS\n",
    "SELECT TRIM(CAST(own_unq_party_id AS VARCHAR)) AS customer_id,\n",
    "       MAX(COALESCE(nb_policies_held, 0)) AS nb_policies_held,\n",
    "       AVG(policyholder_age_new) AS policyholder_age\n",
    "FROM policies_raw GROUP BY 1\n",
    "\"\"\");"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-18",
   "metadata": {},
   "source": [
    "### 3.3 How popular is the candidate?\n",
    "\n",
    "Count past policy rows, distinct buyers and sales in the previous 90 days. Product age and recency tell us how long ago we first and last saw it sell."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-19",
   "metadata": {},
   "outputs": [],
   "source": [
    "sql(\"\"\"CREATE OR REPLACE TABLE product_stats AS\n",
    "SELECT source_date, product4_id,\n",
    "       COUNT(policy_id) AS product_popularity_historical,\n",
    "       COUNT(policy_id) FILTER (WHERE purchase_date >= source_date - 90) AS product_popularity_90d,\n",
    "       COUNT(DISTINCT customer_id) AS product_customers_historical,\n",
    "       source_date - MIN(purchase_date) AS product_age_days,\n",
    "       source_date - MAX(purchase_date) AS product_recency_days\n",
    "FROM snapshots JOIN events ON purchase_date < source_date\n",
    "GROUP BY source_date, product4_id\n",
    "\"\"\");"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-20",
   "metadata": {},
   "source": [
    "### 3.4 Put the V1 inputs on the candidate rows\n",
    "\n",
    "A feature is an input to the model. Product ID is a category, so a larger number carries no special meaning. Customer ID, date and label stay out of the feature list."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-21",
   "metadata": {},
   "outputs": [],
   "source": [
    "sql(\"\"\"CREATE OR REPLACE TABLE v1 AS\n",
    "SELECT * FROM model_rows\n",
    "JOIN customer_stats USING (source_date, customer_id)\n",
    "JOIN profiles USING (customer_id)\n",
    "JOIN product_stats USING (source_date, product4_id)\n",
    "\"\"\")\n",
    "\n",
    "V1_FEATURES = [\n",
    "    \"product4_id\", \"customer_events\", \"owned_products\", \"recency_days\", \"customer_tenure_days\",\n",
    "    \"nb_policies_held\", \"policyholder_age\", \"product_popularity_historical\",\n",
    "    \"product_popularity_90d\", \"product_customers_historical\", \"product_age_days\", \"product_recency_days\",\n",
    "]"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-22",
   "metadata": {},
   "source": [
    "## 4 · Add seven V6 features\n",
    "\n",
    "### 4.1 Which products tend to follow each other?\n",
    "\n",
    "Count a move from A to B if the customer first bought A before they first bought B. Other purchases can occur in between. Same-day pairs have no direction."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-23",
   "metadata": {},
   "outputs": [],
   "source": [
    "sql(\"\"\"CREATE OR REPLACE TABLE owned AS\n",
    "SELECT source_date, customer_id, product4_id, first_date\n",
    "FROM snapshots JOIN first_buy ON first_date < source_date\n",
    "WHERE customer_id IS NOT NULL\n",
    "\"\"\")\n",
    "\n",
    "sql(\"\"\"CREATE OR REPLACE VIEW paths AS\n",
    "SELECT source_date, x.product4_id AS a, y.product4_id AS b, y.first_date AS b_date\n",
    "FROM owned x JOIN owned y USING (source_date, customer_id)\n",
    "WHERE x.first_date < y.first_date\n",
    "\"\"\");"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-24",
   "metadata": {},
   "source": [
    "### 4.2 How strong is the link from A to B?\n",
    "\n",
    "| Measure | Meaning | Example |\n",
    "|---|---|---|\n",
    "| Support | How many customers made this move? | 20 |\n",
    "| Confidence | What fraction of A owners later bought B? | 20 / 100 = 20% |\n",
    "| Lift | How does that compare with the fraction of all customers who own B? | If 10% own B, lift is 2 |\n",
    "\n",
    "Each customer has only one first date per product, so each customer contributes at most one row per directed pair and snapshot."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-25",
   "metadata": {},
   "outputs": [],
   "source": [
    "sql(\"\"\"CREATE OR REPLACE TABLE owners AS\n",
    "SELECT source_date, product4_id, COUNT(*) AS n_owners\n",
    "FROM owned GROUP BY source_date, product4_id\n",
    "\"\"\")\n",
    "\n",
    "sql(\"\"\"CREATE OR REPLACE TABLE transitions AS\n",
    "WITH pairs AS (SELECT source_date, a, b, COUNT(*) AS support FROM paths GROUP BY source_date, a, b),\n",
    "     population AS (SELECT source_date, COUNT(DISTINCT customer_id) AS people FROM owned GROUP BY source_date)\n",
    "SELECT p.source_date, a, b, support, support / x.n_owners AS confidence,\n",
    "       (support / x.n_owners) / (y.n_owners / people) AS lift\n",
    "FROM pairs p JOIN population USING (source_date)\n",
    "JOIN owners x ON p.source_date = x.source_date AND a = x.product4_id\n",
    "JOIN owners y ON p.source_date = y.source_date AND b = y.product4_id\n",
    "\"\"\");"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-26",
   "metadata": {},
   "source": [
    "### 4.3 Turn the links into seven numbers for each candidate\n",
    "\n",
    "If a customer owns A and C, look up A → B and C → B. Summarize the observed links using maximum and average confidence and lift, number of links, maximum support and total support. With no link, V6 uses zeros."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-27",
   "metadata": {},
   "outputs": [],
   "source": [
    "sql(\"\"\"CREATE OR REPLACE VIEW links AS\n",
    "SELECT source_date, customer_id, o.product4_id AS a, m.product4_id AS b\n",
    "FROM model_rows m JOIN owned o USING (source_date, customer_id)\n",
    "\"\"\")\n",
    "\n",
    "sql(\"\"\"CREATE OR REPLACE TABLE v6_links AS\n",
    "SELECT source_date, customer_id, b AS product4_id,\n",
    "       COALESCE(MAX(confidence), 0) AS max_transition_confidence,\n",
    "       COALESCE(AVG(confidence), 0) AS avg_transition_confidence,\n",
    "       COALESCE(MAX(lift), 0) AS max_transition_lift,\n",
    "       COALESCE(AVG(lift), 0) AS avg_transition_lift,\n",
    "       COUNT(support) AS supporting_owned_products,\n",
    "       COALESCE(MAX(support), 0) AS max_transition_customers,\n",
    "       COALESCE(SUM(support), 0) AS total_transition_support\n",
    "FROM links LEFT JOIN transitions USING (source_date, a, b)\n",
    "GROUP BY source_date, customer_id, b\n",
    "\"\"\");"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-28",
   "metadata": {},
   "source": [
    "### 4.4 Make the V6 training and validation sets\n",
    "\n",
    "**V6 = 12 V1 inputs + 7 transition inputs.** We sort the rows so we can check them again after adding V7. The preview shows up to three options for one validation customer. Each column is a candidate. Look for values that change between products."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-29",
   "metadata": {},
   "outputs": [],
   "source": [
    "sql(\"\"\"CREATE OR REPLACE TABLE v6 AS\n",
    "SELECT * FROM v1 JOIN v6_links USING (source_date, customer_id, product4_id)\n",
    "\"\"\")\n",
    "\n",
    "TRANSITIONS = [\n",
    "    \"max_transition_confidence\", \"avg_transition_confidence\", \"max_transition_lift\",\n",
    "    \"avg_transition_lift\", \"supporting_owned_products\", \"max_transition_customers\", \"total_transition_support\",\n",
    "]\n",
    "V6_FEATURES = V1_FEATURES + TRANSITIONS\n",
    "\n",
    "def read_rows(table, split):\n",
    "    return sql(f\"\"\"SELECT * FROM {table} WHERE dataset = '{split}'\n",
    "                   ORDER BY customer_id, source_date, product4_id\"\"\").df()\n",
    "\n",
    "train = read_rows(\"v6\", \"train\")\n",
    "valid = read_rows(\"v6\", \"valid\")\n",
    "assert len(train) + len(valid) == sql(\"SELECT COUNT(*) FROM model_rows\").fetchall()[0][0]\n",
    "print(f\"{len(train):,} training rows, {len(valid):,} validation rows, {len(V6_FEATURES)} inputs\")\n",
    "example_number = 0  # Change this to see another customer, then rerun this cell and 8.3.\n",
    "example_rows = valid.groupby([\"customer_id\", \"source_date\"]).ngroup() == example_number\n",
    "display(valid.loc[example_rows, [\"source_date\", \"label\"] + V6_FEATURES].head(3).T)"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-30",
   "metadata": {},
   "source": [
    "## 5 · Train and compare the original models\n",
    "\n",
    "### 5.1 Teach LightGBM to score a product\n",
    "\n",
    "Each row asks “Will this customer buy this product?” We rank products by the score. Since training skips most negatives, a score of 0.8 does **not** imply an 80% chance of purchase.\n",
    "\n",
    "All models use this function and the original settings. We keep the original product IDs for ranking and only convert them to categories for LightGBM."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-31",
   "metadata": {},
   "outputs": [],
   "source": [
    "def fit_and_score(train_rows, valid_rows, features, seed=42):\n",
    "    X = train_rows[features].copy()\n",
    "    X_valid = valid_rows[features].copy()\n",
    "    for name in [\"product4_id\", \"V7_H2_last_occasion_type\"]:\n",
    "        if name in features:\n",
    "            X[name] = X[name].astype(\"category\")\n",
    "            X_valid[name] = pd.Categorical(X_valid[name], categories=X[name].cat.categories)\n",
    "\n",
    "    model = lgb.LGBMClassifier(\n",
    "        objective=\"binary\", n_estimators=800, learning_rate=0.03, num_leaves=63,\n",
    "        max_depth=-1, min_child_samples=50, subsample=0.8, colsample_bytree=0.8,\n",
    "        random_state=seed, n_jobs=8, verbosity=-1,\n",
    "    )\n",
    "    model.fit(X, train_rows[\"label\"])\n",
    "    return model, model.predict_proba(X_valid)[:, 1]"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-32",
   "metadata": {},
   "source": [
    "### 5.2 Decide what a good list looks like\n",
    "\n",
    "- **Recall@5** · If someone bought two eligible products and one is in our top five, recall is 50%.\n",
    "- **NDCG@5** · A hit at rank 1 earns more credit than one at rank 5. The best possible order scores 1.\n",
    "\n",
    "Average each score over customer and date pairs. Higher is better. Smaller product ID breaks ties."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-33",
   "metadata": {},
   "outputs": [],
   "source": [
    "GROUP = [\"customer_id\", \"source_date\"]\n",
    "answers = valid[GROUP + [\"product4_id\", \"label\"]]\n",
    "assert not answers.duplicated(GROUP + [\"product4_id\"]).any()\n",
    "bought = answers.groupby(GROUP)[\"label\"].sum()\n",
    "assert len(bought) > 0 and bought.min() > 0, \"Check the validation dates and labels.\"\n",
    "\n",
    "def evaluate(scores):\n",
    "    ranked = answers.assign(score=np.asarray(scores)).sort_values(\n",
    "        GROUP + [\"score\", \"product4_id\"], ascending=[True, True, False, True]\n",
    "    )\n",
    "    ranked[\"position\"] = ranked.groupby(GROUP).cumcount() + 1\n",
    "    ranked[\"credit\"] = ranked[\"label\"] / np.log2(ranked[\"position\"] + 1)\n",
    "\n",
    "    result = {}\n",
    "    for k in [1, 5, 10]:\n",
    "        top = ranked[ranked[\"position\"] <= k].groupby(GROUP)\n",
    "        result[f\"Recall@{k}\"] = (top[\"label\"].sum() / bought).mean()\n",
    "        # Best possible credit if every bought product came first.\n",
    "        discounts = 1 / np.log2(np.arange(1, k + 1) + 1)\n",
    "        ideal = discounts.cumsum()[bought.clip(upper=k).to_numpy(dtype=int) - 1]\n",
    "        result[f\"NDCG@{k}\"] = (top[\"credit\"].sum() / ideal).mean()\n",
    "    return pd.Series(result)"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-34",
   "metadata": {},
   "source": [
    "### 5.3 Compare popularity, V1 and V6\n",
    "\n",
    "Popularity puts recent best sellers first. V1 adds customer and product information. V6 adds the links between products.\n",
    "\n",
    "**Original recorded run** · V1 → V6 improved Recall@5 from 0.58513 to 0.60523 and NDCG@5 from 0.41248 to 0.42553. The table below uses your current data."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-35",
   "metadata": {},
   "outputs": [],
   "source": [
    "model1, score1 = fit_and_score(train, valid, V1_FEATURES)\n",
    "model6, score6 = fit_and_score(train, valid, V6_FEATURES)\n",
    "\n",
    "baseline = pd.DataFrame({\n",
    "    \"Popularity\": evaluate(valid[\"product_popularity_90d\"]),\n",
    "    \"V1\": evaluate(score1),\n",
    "    \"V6\": evaluate(score6),\n",
    "})\n",
    "display(baseline.round(5))"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-36",
   "metadata": {},
   "source": [
    "### 5.4 Can V6 do better with a shortlist?\n",
    "\n",
    "Let V6 reorder just the 5, 10 or 15 most popular products. Leave the rest in popularity order. With a shortlist of 5, Recall@5 must match popularity because the same five products remain. NDCG@5 can change."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-37",
   "metadata": {},
   "outputs": [],
   "source": [
    "ranks = answers.assign(pop=valid[\"product_popularity_90d\"], v6=score6)\n",
    "# Rows already have product ID order, so \"first\" resolves ties the same way.\n",
    "positions = ranks.groupby(GROUP)[[\"pop\", \"v6\"]].rank(method=\"first\", ascending=False)\n",
    "shortlists = baseline[[\"Popularity\", \"V6\"]].copy()\n",
    "for n in [5, 10, 15]:\n",
    "    score = np.where(positions[\"pop\"] <= n, 1000 - positions[\"v6\"], -1000 - positions[\"pop\"])\n",
    "    shortlists[f\"Top {n} + V6\"] = evaluate(score)\n",
    "display(shortlists.round(5))"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-38",
   "metadata": {},
   "source": [
    "## 6 · Which V6 features matter?\n",
    "\n",
    "### 6.1 See what the model used\n",
    "\n",
    "**Gain** measures how much a feature helped reduce training error. The original run gave `product4_id` about **37.5%** of total gain and `nb_policies_held` **21.5%**. Does either improve the top five? Test that separately below."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-39",
   "metadata": {},
   "outputs": [],
   "source": [
    "def gain_pct(model):\n",
    "    gain = pd.Series(model.booster_.feature_importance(importance_type=\"gain\"), index=model.feature_name_)\n",
    "    return 100 * gain / gain.sum() if gain.sum() else gain\n",
    "\n",
    "gain6 = gain_pct(model6)\n",
    "display(gain6.sort_values(ascending=False).round(2).to_frame(\"V6 gain %\"))\n",
    "print(f\"Seven transition features together: {gain6[TRANSITIONS].sum():.2f}%\")"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-40",
   "metadata": {},
   "source": [
    "### 6.2 Remove one feature, retrain and check the top five\n",
    "\n",
    "This is called **ablation**. Each test removes one input from a fresh copy of the V6 list. Edit `CHECK_WITHOUT` or use `[]` to skip both extra fits.\n",
    "\n",
    "- If both scores fall, that input helped here. Check product ID again on new products.\n",
    "- If scores hold or rise, test the simpler model on another date.\n",
    "- If policy count or age includes future information, rebuild it as of the snapshot or remove it from both models, even if scores fall."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-41",
   "metadata": {},
   "outputs": [],
   "source": [
    "CHECK_WITHOUT = [\"product4_id\", \"nb_policies_held\"]\n",
    "TOP5 = [\"Recall@5\", \"NDCG@5\"]\n",
    "ablation = {\"V6\": baseline[\"V6\"]}\n",
    "for name in CHECK_WITHOUT:\n",
    "    reduced = [f for f in V6_FEATURES if f != name]\n",
    "    _, scores = fit_and_score(train, valid, reduced)\n",
    "    ablation[f\"Without {name}\"] = evaluate(scores)\n",
    "\n",
    "test = pd.DataFrame(ablation).T[TOP5]\n",
    "display(test.join((test - test.loc[\"V6\"]).add_prefix(\"Change in \")).round(5))"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-42",
   "metadata": {},
   "source": [
    "## 7 · Build V7 on the same rows\n",
    "\n",
    "### 7.1 What did the earlier tests show?\n",
    "\n",
    "First we looked for purchase patterns. Then we added one feature group at a time to V6. These historical changes are averages over seeds 42, 43 and 44. A recall change of +0.00759 means +0.759 percentage points.\n",
    "\n",
    "| Group | What we saw in the data | Δ Recall@5 | Δ NDCG@5 |\n",
    "|---|---|---:|---:|\n",
    "| H1 · Purchase dates | 57% of customers with multiple policies had several on one recorded date. | +0.00021 | +0.00065 |\n",
    "| H2 · New or repeat | Median wait was 1,158 days for a new product and 365 for a repeat. | −0.00411 | −0.00280 |\n",
    "| H3 · Age and channel | Product choices differed by age even within a channel. | +0.00659 | −0.00097 |\n",
    "| **H4 · Recent demand** | Recent sales tracked the next quarter better than lifetime sales at seven snapshots. | **+0.00759** | **+0.00426** |\n",
    "| H5 · Customer groups | Differences were clear mainly within the same product family. | −0.00258 | −0.00339 |\n",
    "\n",
    "**Start with H4.** It performed best on average. Both scores rose for seeds 42 and 44 but fell for 43. No group improved both scores on every seed.\n",
    "\n",
    "**Next tests** · Try recent confidence alone, sales velocity alone, then both together. Add the joint age and channel share to the stronger version. Keep everything else fixed.\n",
    "\n",
    "*Historical sources · V7 handoff for the patterns and V7 Experiment Plan EN, section 1, for the model scores.*"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-43",
   "metadata": {},
   "source": [
    "### 7.2 H1, H2 and H5 share one calculation\n",
    "\n",
    "Three policies on one recorded date count as one occasion. This can reflect a contract month because many dates fall on the first.\n",
    "\n",
    "Type **0** means first occasion, **1** only new products, **2** only repeats and **3** both."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-44",
   "metadata": {},
   "outputs": [],
   "source": [
    "sql(\"\"\"CREATE OR REPLACE TABLE occasions AS\n",
    "WITH dates AS (\n",
    "    SELECT source_date, customer_id, purchase_date,\n",
    "           COUNT(DISTINCT policy_id) AS policies, COUNT(DISTINCT product4_id) AS products,\n",
    "           BOOL_OR(purchase_date = first_date) AS has_new,\n",
    "           BOOL_OR(purchase_date > first_date) AS has_repeat\n",
    "    FROM history JOIN first_buy USING (customer_id, product4_id)\n",
    "    GROUP BY source_date, customer_id, purchase_date\n",
    ")\n",
    "SELECT *, CASE\n",
    "    WHEN purchase_date = MIN(purchase_date) OVER (PARTITION BY source_date, customer_id) THEN 0\n",
    "    WHEN has_new AND has_repeat THEN 3\n",
    "    WHEN has_new THEN 1 ELSE 2 END AS kind\n",
    "FROM dates\n",
    "\"\"\");"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-45",
   "metadata": {},
   "source": [
    "**H1** counts dates and bundles. **H2** describes new and repeat purchases. **H5** flags a single bundled date and customers who first bought within a year.\n",
    "\n",
    "An average of 0s and 1s gives a share. A customer with only one date has no repeat share yet."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-46",
   "metadata": {},
   "outputs": [],
   "source": [
    "sql(\"\"\"CREATE OR REPLACE TABLE customer_v7 AS\n",
    "SELECT source_date, customer_id,\n",
    "       COUNT(*) AS V7_H1_n_purchase_dates,\n",
    "       AVG(policies) AS V7_H1_policies_per_purchase_date,\n",
    "       AVG((policies >= 2 AND products = 1)::INT) AS V7_H1_same_product_multi_date_share,\n",
    "       AVG((products >= 2)::INT) AS V7_H1_multi_product_date_share,\n",
    "\n",
    "       ARG_MAX(kind, purchase_date) AS V7_H2_last_occasion_type,\n",
    "       source_date - MAX(purchase_date) FILTER (WHERE has_new) AS V7_H2_days_since_last_new_product,\n",
    "       AVG((kind = 2)::INT) FILTER (WHERE kind > 0) AS V7_H2_repeat_only_date_share,\n",
    "\n",
    "       (COUNT(*) = 1 AND SUM(policies) >= 2)::INT AS V7_H5_single_date_bundle_flag,\n",
    "       (MIN(purchase_date) >= source_date - 365)::INT AS V7_H5_new_customer_365d_flag\n",
    "FROM occasions GROUP BY source_date, customer_id\n",
    "\"\"\");"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-47",
   "metadata": {},
   "source": [
    "### 7.3 H3 · What do similar customers buy?\n",
    "\n",
    "Use the owner’s age at the snapshot and most frequent channel on their last purchase date. For sales, use age at purchase. `MODE` selects the most frequent value. Unknown ages and channels get their own groups."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-48",
   "metadata": {},
   "outputs": [],
   "source": [
    "sql(\"\"\"CREATE OR REPLACE MACRO age_band(years) AS\n",
    "CASE WHEN years IS NULL OR years < 0 OR years >= 111 THEN 'unknown'\n",
    "     WHEN years < 30 THEN '<30' WHEN years >= 70 THEN '70+'\n",
    "     ELSE CAST(FLOOR(years / 10) * 10 AS INT)::VARCHAR || 's' END\n",
    "\"\"\")\n",
    "\n",
    "sql(\"\"\"CREATE OR REPLACE TABLE segments AS\n",
    "WITH past AS (\n",
    "    SELECT *, MAX(purchase_date) OVER (PARTITION BY source_date, customer_id) AS last_date\n",
    "    FROM history\n",
    ")\n",
    "SELECT source_date, customer_id,\n",
    "       age_band((source_date - MODE(dob ORDER BY dob)\n",
    "           FILTER (WHERE dob BETWEEN DATE '1900-01-01' AND purchase_date)) / 365.25) AS age_group,\n",
    "       COALESCE(MODE(channel ORDER BY channel)\n",
    "           FILTER (WHERE purchase_date = last_date), '(missing)') AS channel\n",
    "FROM past GROUP BY source_date, customer_id\n",
    "\"\"\");"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-49",
   "metadata": {},
   "source": [
    "**Count the last 90 days of sales.** Suppose B had 8 of a group’s 100 sales and a 2% share overall. To soften extreme values in small groups, add 50 sales at the overall mix. B’s adjusted share is (8 + 50 × 0.02) / (100 + 50) = 6%."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-50",
   "metadata": {},
   "outputs": [],
   "source": [
    "sql(\"\"\"CREATE OR REPLACE TABLE sales90 AS\n",
    "SELECT source_date, product4_id, age_band((purchase_date - dob) / 365.25) AS age_group,\n",
    "       COALESCE(channel, '(missing)') AS channel\n",
    "FROM snapshots JOIN events ON purchase_date >= source_date - 90 AND purchase_date < source_date\n",
    "\"\"\")\n",
    "\n",
    "sql(\"\"\"CREATE OR REPLACE TABLE overall_mix AS\n",
    "SELECT source_date, product4_id, COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY source_date) AS share\n",
    "FROM sales90 GROUP BY source_date, product4_id\n",
    "\"\"\");"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-51",
   "metadata": {},
   "source": [
    "**Repeat for age, channel and both together.** We also flag missing channels. In the earlier run, 9.62% of training rows and 0.94% of validation rows lacked a channel."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-52",
   "metadata": {},
   "outputs": [],
   "source": [
    "def product_share(group, name):\n",
    "    sql(f\"\"\"\n",
    "    CREATE OR REPLACE TABLE mix_{name} AS\n",
    "    WITH sales AS (SELECT source_date, {group}, product4_id, COUNT(*) AS sold FROM sales90 GROUP BY ALL),\n",
    "         totals AS (SELECT source_date, {group}, COUNT(*) AS total FROM sales90 GROUP BY ALL)\n",
    "    SELECT source_date, customer_id, product4_id,\n",
    "           (COALESCE(sold, 0) + 50 * COALESCE(share, 0)) / (COALESCE(total, 0) + 50)\n",
    "           AS V7_H3_{name}_product_share_90d\n",
    "    FROM model_rows JOIN segments USING (source_date, customer_id)\n",
    "    LEFT JOIN overall_mix USING (source_date, product4_id)\n",
    "    LEFT JOIN sales USING (source_date, {group}, product4_id)\n",
    "    LEFT JOIN totals USING (source_date, {group})\n",
    "    \"\"\")\n",
    "\n",
    "product_share(\"age_group\", \"age\")\n",
    "product_share(\"channel\", \"channel\")\n",
    "product_share(\"age_group, channel\", \"age_channel\")"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-53",
   "metadata": {},
   "source": [
    "### 7.4 H4 · Are the same product links still useful today?\n",
    "\n",
    "Keep A → B moves where B was first bought in the last 1,095 days and at least 30 customers made the move. Divide by all past A owners. With no qualifying link, confidence and support stay missing and the flag becomes 1."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-54",
   "metadata": {},
   "outputs": [],
   "source": [
    "sql(\"\"\"CREATE OR REPLACE TABLE recent_links AS\n",
    "WITH recent AS (\n",
    "    SELECT source_date, a, b, COUNT(*) AS support\n",
    "    FROM paths WHERE b_date >= source_date - 1095\n",
    "    GROUP BY source_date, a, b HAVING COUNT(*) >= 30\n",
    ")\n",
    "SELECT source_date, customer_id, b AS product4_id,\n",
    "       MAX(support / n_owners) AS V7_H4_recent_transition_conf_max,\n",
    "       MAX(support) AS V7_H4_recent_transition_support_max,\n",
    "       (COUNT(support) = 0)::INT AS V7_H4_recent_transition_missing_flag\n",
    "FROM links\n",
    "JOIN (SELECT source_date, product4_id AS a, n_owners FROM owners) USING (source_date, a)\n",
    "LEFT JOIN recent USING (source_date, a, b)\n",
    "GROUP BY source_date, customer_id, b\n",
    "\"\"\");"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-55",
   "metadata": {},
   "source": [
    "**Is the product selling faster?** Compare sales per day in the latest 90 days with the previous 275. Adding 1 avoids division by zero. Above 1 suggests growth. Watch for new launches with almost no earlier sales."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-56",
   "metadata": {},
   "outputs": [],
   "source": [
    "sql(\"\"\"CREATE OR REPLACE TABLE velocity AS\n",
    "WITH sales AS (\n",
    "    SELECT source_date, product4_id,\n",
    "           COUNT(*) FILTER (WHERE purchase_date >= source_date - 90) AS recent,\n",
    "           COUNT(*) FILTER (WHERE purchase_date <  source_date - 90) AS prior\n",
    "    FROM snapshots JOIN events ON purchase_date >= source_date - 365 AND purchase_date < source_date\n",
    "    GROUP BY source_date, product4_id\n",
    ")\n",
    "SELECT source_date, product4_id,\n",
    "       ((recent + 1) / 90) / ((prior + 1) / 275) AS V7_H4_sales_velocity_ratio\n",
    "FROM sales\n",
    "\"\"\");"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-57",
   "metadata": {},
   "source": [
    "### 7.5 Attach the 17 new columns and check the rows\n",
    "\n",
    "The new frames `train7` and `valid7` keep every V6 row. We check every original value, including IDs and labels. LightGBM can handle undefined repeat shares and missing links."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-58",
   "metadata": {},
   "outputs": [],
   "source": [
    "sql(\"\"\"CREATE OR REPLACE TABLE v6_plus_v7 AS\n",
    "SELECT * EXCLUDE (age_group, channel), (channel = '(missing)')::INT AS V7_H3_channel_missing_flag\n",
    "FROM v6\n",
    "LEFT JOIN customer_v7 USING (source_date, customer_id)\n",
    "LEFT JOIN segments USING (source_date, customer_id)\n",
    "LEFT JOIN mix_age USING (source_date, customer_id, product4_id)\n",
    "LEFT JOIN mix_channel USING (source_date, customer_id, product4_id)\n",
    "LEFT JOIN mix_age_channel USING (source_date, customer_id, product4_id)\n",
    "LEFT JOIN recent_links USING (source_date, customer_id, product4_id)\n",
    "LEFT JOIN velocity USING (source_date, product4_id)\n",
    "\"\"\")\n",
    "\n",
    "train7 = read_rows(\"v6_plus_v7\", \"train\")\n",
    "valid7 = read_rows(\"v6_plus_v7\", \"valid\")\n",
    "pd.testing.assert_frame_equal(train, train7[train.columns])\n",
    "pd.testing.assert_frame_equal(valid, valid7[valid.columns])\n",
    "all_v7 = sorted(c for c in train7 if c.startswith(\"V7_\"))\n",
    "print(f\"Same rows and labels. Added {len(all_v7)} features.\")\n",
    "display(pd.DataFrame({\"Train missing %\": 100 * train7[all_v7].isna().mean(),\n",
    "                      \"Valid missing %\": 100 * valid7[all_v7].isna().mean()}).round(2))"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-59",
   "metadata": {},
   "source": [
    "## 8 · Compare V6 with V6 + V7\n",
    "\n",
    "### 8.1 Edit this list to choose the V7 inputs\n",
    "\n",
    "**Edit only `V7_FEATURES` and rerun from here.** Remove a `#` to include a feature. Add a `#` to disable it.\n",
    "\n",
    "The four H4 inputs start on. Try switching on `V7_H3_age_channel_product_share_90d` next. Use `V7_FEATURES = all_v7` for all 17 or `V7_FEATURES = []` to repeat V6."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-60",
   "metadata": {},
   "outputs": [],
   "source": [
    "V7_FEATURES = [\n",
    "    # \"V7_H1_n_purchase_dates\",\n",
    "    # \"V7_H1_policies_per_purchase_date\",\n",
    "    # \"V7_H1_same_product_multi_date_share\",\n",
    "    # \"V7_H1_multi_product_date_share\",\n",
    "\n",
    "    # \"V7_H2_last_occasion_type\",\n",
    "    # \"V7_H2_days_since_last_new_product\",\n",
    "    # \"V7_H2_repeat_only_date_share\",\n",
    "\n",
    "    # \"V7_H3_age_product_share_90d\",\n",
    "    # \"V7_H3_channel_product_share_90d\",\n",
    "    # \"V7_H3_age_channel_product_share_90d\",\n",
    "    # \"V7_H3_channel_missing_flag\",\n",
    "\n",
    "    \"V7_H4_recent_transition_conf_max\",\n",
    "    \"V7_H4_recent_transition_support_max\",\n",
    "    \"V7_H4_recent_transition_missing_flag\",\n",
    "    \"V7_H4_sales_velocity_ratio\",\n",
    "\n",
    "    # \"V7_H5_single_date_bundle_flag\",\n",
    "    # \"V7_H5_new_customer_365d_flag\",\n",
    "]"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-61",
   "metadata": {},
   "source": [
    "### 8.2 Train once more and compare\n",
    "\n",
    "**Change = new score − V6 score.** A Recall@5 change of +0.01 is one percentage point. If recall rises and NDCG falls, we found more purchases but some hits moved lower.\n",
    "\n",
    "The second table shows whether the new inputs took gain away from product ID, policy count or popularity. Use the ranking scores to decide what to keep."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-62",
   "metadata": {},
   "outputs": [],
   "source": [
    "selected = V6_FEATURES + V7_FEATURES\n",
    "print(f\"Training with {len(V6_FEATURES)} baseline inputs and {len(V7_FEATURES)} new inputs.\")\n",
    "model7, score7 = fit_and_score(train7, valid7, selected)\n",
    "\n",
    "comparison = pd.DataFrame({\"V6\": baseline[\"V6\"], \"V6 + V7\": evaluate(score7)})\n",
    "comparison[\"Change\"] = comparison[\"V6 + V7\"] - comparison[\"V6\"]\n",
    "display(comparison.round(5))\n",
    "\n",
    "watch = [\"product4_id\", \"nb_policies_held\", \"product_popularity_90d\"] + V7_FEATURES\n",
    "gains = pd.DataFrame({\"V6 gain %\": gain6, \"V6 + V7 gain %\": gain_pct(model7)})\n",
    "display(gains.loc[watch].round(2).fillna(\"—\"))"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-63",
   "metadata": {},
   "source": [
    "### 8.3 See what changed for one customer\n",
    "\n",
    "These products made either model’s top five for the customer from 4.4. A smaller rank is better. When a purchased product (`label = 1`) moves from rank 7 to 3, we gain a hit."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-64",
   "metadata": {},
   "outputs": [],
   "source": [
    "example = answers.assign(old=score6, new=score7).loc[example_rows].copy()\n",
    "example[[\"V6 rank\", \"V6 + V7 rank\"]] = example[[\"old\", \"new\"]].rank(ascending=False, method=\"first\").astype(int)\n",
    "example = example[(example[\"V6 rank\"] <= 5) | (example[\"V6 + V7 rank\"] <= 5)]\n",
    "example = example.merge(sql(\"SELECT * FROM catalog\").df(), on=\"product4_id\")\n",
    "display(example.sort_values(\"V6 + V7 rank\")[[\"product4\", \"label\", \"V6 rank\", \"V6 + V7 rank\"]].reset_index(drop=True))"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-65",
   "metadata": {},
   "source": [
    "### 8.4 Optional · Check whether the improvement repeats\n",
    "\n",
    "A **seed** controls the model’s randomness. Set `EXTRA_SEEDS = [43, 44]` to run four extra fits and compare like with like. The first row reuses seed 42."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "step-66",
   "metadata": {},
   "outputs": [],
   "source": [
    "EXTRA_SEEDS = []\n",
    "changes = {42: comparison.loc[TOP5, \"Change\"]}\n",
    "for seed in EXTRA_SEEDS:\n",
    "    _, old = fit_and_score(train, valid, V6_FEATURES, seed)\n",
    "    _, new = fit_and_score(train7, valid7, selected, seed)\n",
    "    changes[seed] = (evaluate(new) - evaluate(old))[TOP5]\n",
    "\n",
    "display(pd.DataFrame(changes).T.rename_axis(\"Seed\").add_prefix(\"Change in \").round(5))"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "step-67",
   "metadata": {},
   "source": [
    "**How to decide** · Look for both scores to rise on all three seeds. Mixed signs mean uncertainty. Confirm on an untouched later date, using only training outcomes and profile data available by that date."
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
