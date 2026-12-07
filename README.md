
* 🌍  Valencia, Spain
* 🖥️  LinkedIn [Carlos Canut](http://www.linkedin.com/in/carlos-canut-06b322181)
* ✉️  You can contact me at [canutdominguez@gmail.com](mailto:canutdominguez@gmail.com)

We'll follow the same approach as the original STT Cross Sell notebook, deriving the database and table names from `OUTPUT_ADLS_PATH`.

**No additional Synapse pipeline parameters are required.** You can keep your existing `INPUT_ADLS_PATH`, `OUTPUT_ADLS_PATH` and `MODEL_PATH`.

I'm assuming the original naming convention uses the last two directories of the output path. We haven't seen the original extraction code yet, so verify this convention against your team's folder structure.

For example:

```text
abfss://ddz@storageaccount.dfs.core.windows.net/RECOMMENDATION/INACTIVE_CUSTOMERS/
```

| Variable | Automatically derived value |
|---|---|
| `output_schema_name` | `RECOMMENDATION` |
| `output_table` | `INACTIVE_CUSTOMERS` |
| `table_identifier` | `` `RECOMMENDATION`.`INACTIVE_CUSTOMERS` `` |
| `output_path` | Original ADLS output directory |

I've also aligned the internal variable names with the original notebook, so both implementations are easier to maintain.

# Cell 1 — Markdown

```markdown
# 14. Write output

Publish the inactive customer product recommendation snapshot to
the configured ADLS output directory and register the corresponding
external table in the Spark catalog.

## 14.1. Output configuration and validation

Derive the database and table identifiers from the ADLS output
folder structure.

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
from urllib.parse import urlparse
from pyspark.sql import functions as F

CUSTOMER_KEY = "customer_id"
RANKS = [1, 2, 3, 4, 5]
SINGLE_FILE = True
SHOW_SAMPLE = False

output_path = OUTPUT_ADLS_PATH.strip().rstrip("/")


# ============================================================
# OUTPUT PATH VALIDATION
# ============================================================

def validate_adls_path(path):

    path = path.strip().rstrip("/")

    if not re.fullmatch(
        r"abfss://[\w-]+@[\w.-]+/[\w ./=-]+",
        path
    ):
        raise ValueError(
            f"Invalid ADLS directory path: {path}"
        )

    if any(
        part in ("", ".", "..")
        for part in urlparse(path).path.strip("/").split("/")
    ):
        raise ValueError(
            f"Ambiguous ADLS directory path: {path}"
        )

    return path


output_path = validate_adls_path(output_path)

input_paths = [INPUT_ADLS_PATH]

if MODEL_PATH.strip().lower().startswith("abfss://"):
    input_paths.append(MODEL_PATH)

for input_path in input_paths:

    input_path = validate_adls_path(input_path)

    if (
        output_path == input_path
        or output_path.startswith(input_path + "/")
        or input_path.startswith(output_path + "/")
    ):
        raise ValueError(
            f"Output path overlaps an input path: {input_path}"
        )

print("[SUCCESS] Output path validated.")


# ============================================================
# DERIVE DATABASE AND TABLE IDENTIFIERS
# ============================================================

output_folders = (
    urlparse(output_path)
    .path
    .strip("/")
    .split("/")
)

if len(output_folders) < 2:
    raise ValueError(
        "Output path must contain at least two directories "
        "to derive the database and table names."
    )

output_schema_name = output_folders[-2]
output_table = output_folders[-1]

for identifier in (output_schema_name, output_table):

    if not re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_]*",
        identifier
    ):
        raise ValueError(
            f"Invalid Spark catalog identifier: {identifier}"
        )

table_identifier = f"`{output_schema_name}`.`{output_table}`"

table_name = f"{output_schema_name}.{output_table}"

print(f"[INFO] Output path: {output_path}")
print(f"[INFO] Database: {output_schema_name}")
print(f"[INFO] Table: {output_table}")
print(f"[INFO] Table identifier: {table_identifier}")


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
            f"{label} does not match the expected "
            "output columns and ordering."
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
        raise ValueError(
            f"{label} is empty."
        )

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


expected_row_count = validate_rows(
    final_output_df,
    "Final recommendation dataset"
)
```

# Cell 3 — Markdown

```markdown
## 14.2. Parquet persistence and external table registration

Ensure that the database derived from the output directory exists
in the Spark catalog.

Validate the existing external table configuration and persist the
recommendation dataset to ADLS using Parquet format and full
snapshot replacement.

Create the external table if it does not exist, or refresh its
metadata to reflect the newly published dataset.
```

# Cell 4 — Python

```python
# ============================================================
# DATABASE VALIDATION
# ============================================================

if not spark.catalog.databaseExists(output_schema_name):

    spark.sql(
        f"CREATE DATABASE IF NOT EXISTS `{output_schema_name}`"
    )

    print(f"[SUCCESS] Database created: {output_schema_name}")

else:

    print(f"[INFO] Database already exists: {output_schema_name}")


# ============================================================
# EXTERNAL TABLE VALIDATION
# ============================================================

def validate_external_table():

    details = spark.sql(
        f"DESCRIBE TABLE EXTENDED {table_identifier}"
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
            f"Expected an external table: {table_identifier}"
        )

    if metadata.get("Provider", "").lower() != "parquet":
        raise ValueError(
            f"Expected a Parquet table: {table_identifier}"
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

    registered_types = spark.table(table_identifier).dtypes

    if registered_types != expected_types:
        raise ValueError(
            f"Schema mismatch detected for {table_identifier}."
        )


table_exists = spark.catalog.tableExists(table_name)

if table_exists:

    validate_external_table()

    print(f"[SUCCESS] Existing table validated: {table_identifier}")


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

print(f"[SUCCESS] Recommendation dataset written to {output_path}")


# ============================================================
# CREATE OR REFRESH TABLE
# ============================================================

if not table_exists:

    spark.sql(
        f"""
        CREATE TABLE {table_identifier}
        USING PARQUET
        LOCATION '{output_path}'
        """
    )

    print(f"[SUCCESS] Created table: {table_identifier}")

else:

    spark.catalog.refreshTable(table_name)

    print(f"[SUCCESS] Refreshed table: {table_identifier}")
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

validate_external_table()

written_df = spark.table(table_identifier)

output_row_count = validate_rows(
    written_df,
    "Published recommendation dataset"
)

print("[SUCCESS] External table validated.")


# ============================================================
# OUTPUT RECONCILIATION
# ============================================================

if output_row_count != expected_row_count:
    raise RuntimeError(
        f"Output reconciliation failed. "
        f"Expected {expected_row_count:,} records, "
        f"found {output_row_count:,} records."
    )

print(
    f"[SUCCESS] Verified {output_table}: "
    f"{output_row_count:,} rows with unique customer_id values."
)


# ============================================================
# PUBLICATION SUMMARY
# ============================================================

print("=" * 60)
print("[SUCCESS] RECOMMENDATION OUTPUT VERIFIED")
print("=" * 60)

print(f"Database: {output_schema_name}")
print(f"External table: {table_identifier}")
print(f"ADLS location: {output_path}")
print(f"Storage format: PARQUET")
print(f"Model version: {MODEL_VERSION}")
print(f"Batch ID: {BATCH_ID}")
print(f"Execution timestamp: {RUN_TIMESTAMP_UTC}")
print(f"Expected records: {expected_row_count:,}")
print(f"Published records: {output_row_count:,}")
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

## What you can now remove from your existing notebook

If these variables were only being used for output publication, you can remove their previous definitions:

```python
DDZ_DATABASE
OUTPUT_TABLE
FULL_OUTPUT_TABLE
```

They are now replaced by dynamically generated variables.

| Previous variable | New variable | Source |
|---|---|---|
| `DDZ_DATABASE` | `output_schema_name` | Second-to-last folder |
| `OUTPUT_TABLE` | `output_table` | Last folder |
| `FULL_OUTPUT_TABLE` | `table_identifier` | Combination of both |
| `OUTPUT_ADLS_PATH` | `output_path` | Existing pipeline parameter |

## Final Synapse architecture

```mermaid
flowchart TD
    A["Synapse Pipeline"] --> B["INPUT_ADLS_PATH"]
    A --> C["MODEL_PATH"]
    A --> D["OUTPUT_ADLS_PATH"]

    B --> E["Recommendation Notebook"]
    C --> E
    E --> F["final_output_df"]

    D --> G["Extract folder names"]
    G --> H["output_schema_name"]
    G --> I["output_table"]

    H --> J["Spark Catalog"]
    I --> J

    F --> K["Write Parquet"]
    D --> K
    K --> L["ADLS output directory"]

    J -.->|External table location| L

    style A fill:#2563eb,color:#fff
    style J fill:#9333ea,color:#fff
    style L fill:#16803c,color:#fff
```

**One important thing before executing:** run the first Python cell independently and check the printed database and table names.

If your actual output path ends in something like:

```text
.../DDZ_RECOMMENDATION/INACTIVE_CUSTOMERS/
```

The resulting table will be:

```sql
`DDZ_RECOMMENDATION`.`INACTIVE_CUSTOMERS`
```

If your output path only contains a single directory after the storage account, the validation will deliberately stop because there aren't enough folder names to derive both identifiers.

The updated folder inference hasn't been tested against your actual ADLS structure. Once you confirm the inferred identifiers match your team's naming convention, you can proceed with the second Python cell, which performs the full overwrite.
