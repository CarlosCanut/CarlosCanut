
* 🌍  Valencia, Spain
* 🖥️  LinkedIn [Carlos Canut](http://www.linkedin.com/in/carlos-canut-06b322181)
* ✉️  You can contact me at [canutdominguez@gmail.com](mailto:canutdominguez@gmail.com)

I'd consolidate everything into **3 Markdown cells and 3 Python cells**, keeping only the section separator comments and removing the individual explanatory comments.

# Cell 1 — Markdown

```markdown
# 14. Write output

Publish the final inactive customer product recommendations to ADLS
in Parquet format and register the corresponding external table
in the Spark catalog.

## 14.1. Output configuration and validation

Validate the output destination, recommendation ranks, customer
uniqueness, expected schema and execution metadata before replacing
the previous snapshot.
```

# Cell 2 — Python

```python
# ============================================================
# OUTPUT CONFIGURATION
# ============================================================

import re
from pyspark.sql import functions as F

CUSTOMER_KEY = "customer_id"
RANKS = [1, 2, 3, 4, 5]
SINGLE_FILE = True
SHOW_SAMPLE = False
INPUT_PATHS = []

output_path = OUTPUT_ADLS_PATH.strip().rstrip("/")
database = DDZ_DATABASE.strip()
table_name = FULL_OUTPUT_TABLE.strip()


# ============================================================
# OUTPUT PATH AND IDENTIFIER VALIDATION
# ============================================================

if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", database):
    raise ValueError(f"Invalid database name: {database}")

if not re.fullmatch(
    re.escape(database) + r"\.[A-Za-z_][A-Za-z0-9_]*",
    table_name,
    re.IGNORECASE
):
    raise ValueError(f"Invalid table name: {table_name}")

table_id = ".".join(
    f"`{part}`" for part in table_name.split(".")
)

def check_path(path):
    path = path.strip().rstrip("/")

    if not re.fullmatch(
        r"abfss://[\w-]+@[\w.-]+/[\w ./=-]+",
        path
    ):
        raise ValueError(f"Invalid ADLS path: {path}")

    if any(
        part in ("", ".", "..")
        for part in path.split("/")[3:]
    ):
        raise ValueError(f"Ambiguous ADLS path: {path}")

    return path

output_path = check_path(output_path)

for source_path in INPUT_PATHS:
    source_path = check_path(source_path)

    if (
        output_path == source_path
        or output_path.startswith(source_path + "/")
        or source_path.startswith(output_path + "/")
    ):
        raise ValueError(
            f"Output path overlaps an input path: {source_path}"
        )

if not INPUT_PATHS:
    print("[WARNING] Input path overlap validation skipped.")

print("[SUCCESS] Output configuration validated.")


# ============================================================
# RECOMMENDATION RANK VALIDATION
# ============================================================

recommendation_slots = (
    final_output_long_df
    .groupBy(CUSTOMER_KEY, "recommendation_rank")
    .count()
)

rank = F.col("recommendation_rank")

invalid_slots = recommendation_slots.filter(
    F.col(CUSTOMER_KEY).isNull()
    | rank.isNull()
    | ~rank.isin(RANKS)
    | (F.col("count") > 1)
)

if invalid_slots.limit(1).count() > 0:
    raise ValueError(
        "Invalid customer identifiers, recommendation ranks "
        "or duplicate customer/rank combinations detected."
    )

print("[SUCCESS] Recommendation ranks validated.")


# ============================================================
# EXPECTED OUTPUT SCHEMA
# ============================================================

rank_fields = [
    "recommended_product",
    "recommendation_likelihood",
    "reason_code",
    "recommendation_explanation",
    "buying_reason",
    "agent_conversation_starter"
]

expected_columns = (
    [
        CUSTOMER_KEY,
        "scoring_date",
        "current_product"
    ]
    + [
        f"{field}_{position}"
        for position in RANKS
        for field in rank_fields
    ]
    + [
        "model_version",
        "batch_id",
        "record_created_timestamp"
    ]
)

expected_types = final_output_df.dtypes


# ============================================================
# OUTPUT DATA VALIDATION
# ============================================================

def validate_rows(df, label):

    if df.columns != expected_columns:
        raise ValueError(
            f"{label} does not match the expected output schema."
        )

    wrong_run = (
        ~F.col("model_version").eqNullSafe(
            F.lit(str(MODEL_VERSION))
        )
        | ~F.col("batch_id").eqNullSafe(
            F.lit(str(BATCH_ID))
        )
        | F.col("record_created_timestamp").isNull()
        | ~F.col("record_created_timestamp").eqNullSafe(
            F.lit(str(RUN_TIMESTAMP_UTC)).cast("timestamp")
        )
    )

    filled_recommendations = sum(
        F.col(f"recommended_product_{i}")
        .isNotNull()
        .cast("int")
        for i in RANKS
    )

    stats = df.agg(
        F.count("*").alias("rows"),
        F.count(CUSTOMER_KEY).alias("known_ids"),
        F.countDistinct(CUSTOMER_KEY).alias("customers"),
        F.count(F.when(wrong_run, 1)).alias("wrong_run"),
        F.count(
            F.when(filled_recommendations < 5, 1)
        ).alias("partial")
    ).first()

    if stats.rows == 0:
        raise ValueError(f"{label} is empty.")

    if stats.known_ids != stats.rows:
        raise ValueError(
            f"{label} contains null customer identifiers."
        )

    if stats.customers != stats.rows:
        raise ValueError(
            f"{label} contains duplicate customer records."
        )

    if stats.wrong_run > 0:
        raise ValueError(
            f"{label} contains inconsistent execution metadata."
        )

    print(f"[SUCCESS] {label} validated.")
    print(f"Total records: {stats.rows:,}")
    print(f"Unique customers: {stats.customers:,}")
    print(f"Customers with fewer than 5 recommendations: {stats.partial:,}")

    return stats.rows


expected_rows = validate_rows(
    final_output_df,
    "Final recommendation dataset"
)
```

# Cell 3 — Markdown

```markdown
## 14.2. Parquet persistence and external table registration

Ensure that the target Spark database exists and validate the
existing external table configuration.

Persist the recommendation dataset to ADLS using Parquet format
and full snapshot replacement.

Create the external table if it does not exist, or refresh its
metadata to reflect the newly published dataset.
```

# Cell 4 — Python

```python
# ============================================================
# DATABASE VALIDATION
# ============================================================

spark.sql(
    f"CREATE DATABASE IF NOT EXISTS `{database}`"
)

print(f"[SUCCESS] Database available: {database}")


# ============================================================
# EXTERNAL TABLE VALIDATION
# ============================================================

def check_table():

    details = spark.sql(
        f"DESCRIBE TABLE EXTENDED {table_id}"
    ).collect()

    metadata = {}
    in_details = False

    for row in details:
        name = (row[0] or "").strip()

        if name.startswith("# Detailed Table Information"):
            in_details = True

        elif in_details:
            metadata[name] = (row[1] or "").strip()

    if metadata.get("Type", "").upper() != "EXTERNAL":
        raise ValueError(
            f"Expected an external table: {table_name}"
        )

    if metadata.get("Provider", "").lower() != "parquet":
        raise ValueError(
            f"Expected a Parquet table: {table_name}"
        )

    registered_location = metadata.get(
        "Location", ""
    ).rstrip("/")

    if registered_location != output_path:
        raise ValueError(
            f"Table location mismatch. "
            f"Expected {output_path}, "
            f"found {registered_location}."
        )

    if spark.table(table_id).dtypes != expected_types:
        raise ValueError(
            f"Schema mismatch detected for {table_name}."
        )


table_exists = spark.catalog.tableExists(table_name)

if table_exists:
    check_table()
    print(f"[SUCCESS] Existing table validated: {table_name}")


# ============================================================
# WRITE PARQUET DATA
# ============================================================

write_df = (
    final_output_df.coalesce(1)
    if SINGLE_FILE
    else final_output_df
)

(
    write_df
    .write
    .mode("overwrite")
    .parquet(output_path)
)

print(f"[SUCCESS] Parquet written to {output_path}")


# ============================================================
# CREATE OR REFRESH EXTERNAL TABLE
# ============================================================

if not table_exists:

    spark.sql(
        f"""
        CREATE TABLE {table_id}
        USING PARQUET
        LOCATION '{output_path}'
        """
    )

    print(f"[SUCCESS] External table created: {table_name}")

else:

    spark.catalog.refreshTable(table_name)

    print(f"[SUCCESS] External table refreshed: {table_name}")
```

# Cell 5 — Markdown

```markdown
## 14.3. Output reconciliation and inspection

Verify the persisted Parquet schema and registered external table
against the original recommendation dataset.

Validate record counts, customer uniqueness and execution metadata
to ensure successful publication.

Display the final output schema and optionally preview the published
recommendation records.
```

# Cell 6 — Python

```python
# ============================================================
# PARQUET SCHEMA VALIDATION
# ============================================================

parquet_df = spark.read.parquet(output_path)

if parquet_df.dtypes != expected_types:
    raise RuntimeError(
        "The persisted Parquet schema does not match "
        "the original recommendation schema."
    )

print("[SUCCESS] Parquet schema validated.")


# ============================================================
# EXTERNAL TABLE VALIDATION
# ============================================================

check_table()

written_df = spark.table(table_id)

written_rows = validate_rows(
    written_df,
    "Published recommendation dataset"
)

print("[SUCCESS] External table validated.")


# ============================================================
# OUTPUT RECONCILIATION
# ============================================================

if written_rows != expected_rows:
    raise RuntimeError(
        f"Output reconciliation failed. "
        f"Expected {expected_rows:,} records, "
        f"found {written_rows:,} records."
    )

print("[SUCCESS] Output reconciliation completed.")


# ============================================================
# PUBLICATION SUMMARY
# ============================================================

print("=" * 60)
print("[SUCCESS] RECOMMENDATION OUTPUT VERIFIED")
print("=" * 60)

print(f"Database: {database}")
print(f"External table: {table_name}")
print(f"ADLS location: {output_path}")
print(f"Storage format: PARQUET")
print(f"Model version: {MODEL_VERSION}")
print(f"Batch ID: {BATCH_ID}")
print(f"Execution timestamp: {RUN_TIMESTAMP_UTC}")
print(f"Expected records: {expected_rows:,}")
print(f"Published records: {written_rows:,}")
print(f"Total columns: {len(written_df.columns)}")

print("=" * 60)


# ============================================================
# OUTPUT SCHEMA INSPECTION
# ============================================================

schema_df = spark.createDataFrame(
    written_df.dtypes,
    ["column_name", "data_type"]
)

display(schema_df)


# ============================================================
# OUTPUT DATA PREVIEW
# ============================================================

if SHOW_SAMPLE:
    display(written_df.limit(10))
```

---

This leaves you with a much cleaner notebook structure.

| Code cell | Responsibility | Modifies stored data |
|---|---|---|
| **14.1** | Configuration and pre-write validation | No |
| **14.2** | Database creation, Parquet persistence and table registration | Yes |
| **14.3** | Post-write validation and inspection | No |

You can remove your previous `duplicate_customer_count` block since it's covered by `validate_rows()`.

Remember to populate `INPUT_PATHS` if you want directory overlap protection. The second code cell performs a full overwrite without automatic rollback.
