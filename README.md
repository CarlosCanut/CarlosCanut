
* 🌍  Valencia, Spain
* 🖥️  LinkedIn [Carlos Canut](http://www.linkedin.com/in/carlos-canut-06b322181)
* ✉️  You can contact me at [canutdominguez@gmail.com](mailto:canutdominguez@gmail.com)


Replace your existing **Section 14. Write output** with the following cells, in order.

Keep your previous section, including `final_output_long_df`, `customer_columns_df`, `final_output_df` and `createOrReplaceTempView()`. You can remove the existing `duplicate_customer_count` validation because I've integrated it into section 14.3.

Each block below represents a separate notebook cell. I've written the Markdown descriptions in a professional style suitable for your production notebook and included explanatory Python comments.

# Cell 1 — Markdown

```markdown
# 14. Write output

Publish the final inactive customer product recommendations to Azure Data Lake
Storage (ADLS) in Parquet format and register the corresponding external
table in the Spark catalog.

The output follows a full snapshot replacement strategy, containing one
record per customer and up to five ranked product recommendations.

The publication process includes:

- Output configuration and path validation.
- Recommendation and customer data quality validation.
- Database and external table validation.
- Parquet data persistence.
- External table creation or refresh.
- Post-write data reconciliation and schema verification.
```

# Cell 2 — Markdown

```markdown
## 14.1. Output configuration

Define the output storage location, Spark catalog identifiers and
validation parameters.

The output dataset contains one record per customer, with five
recommendation positions and their associated likelihoods, reason
codes, explanations and conversation starters.
```

# Cell 3 — Python

```python
# ============================================================
# OUTPUT CONFIGURATION
# ============================================================

# Import regular expressions for validating paths and identifiers.
import re

# Import PySpark functions for DataFrame transformations and validations.
from pyspark.sql import functions as F


# ------------------------------------------------------------
# Output settings
# ------------------------------------------------------------

# Define the unique identifier of each output record.
CUSTOMER_KEY = "customer_id"

# Define the expected recommendation ranking positions.
RANKS = [1, 2, 3, 4, 5]

# Generate a single Parquet data file.
# Set to False to allow Spark to write multiple files in parallel.
SINGLE_FILE = True

# Enable or disable the display of sample customer records.
# Keep disabled for scheduled production executions.
SHOW_SAMPLE = False

# Define input ADLS directories that must be protected from overwriting.
# Populate this list with the input path variables used in previous sections.
INPUT_PATHS = []


# ------------------------------------------------------------
# Output identifiers
# ------------------------------------------------------------

# Retrieve the configured ADLS output directory.
# Remove whitespace and trailing slashes for consistent comparisons.
output_path = OUTPUT_ADLS_PATH.strip().rstrip("/")

# Retrieve the configured Spark database name.
database = DDZ_DATABASE.strip()

# Retrieve the fully qualified table name in database.table format.
table_name = FULL_OUTPUT_TABLE.strip()


# ------------------------------------------------------------
# Configuration summary
# ------------------------------------------------------------

# Display the output configuration for execution traceability.
print("[INFO] Output configuration")
print(f"Database: {database}")
print(f"Table: {table_name}")
print(f"ADLS path: {output_path}")
print(f"Customer key: {CUSTOMER_KEY}")
print(f"Single file: {SINGLE_FILE}")
print(f"Output columns: {len(final_output_df.columns)}")
```

**Note:** `INPUT_PATHS` is the only configuration here that you'll need to populate manually if you want input/output overlap protection. I haven't seen the names of your original source paths.

# Cell 4 — Markdown

```markdown
## 14.2. Output path and identifier validation

Validate the configured database name, external table identifier and
ADLS output directory before performing any write operation.

Ensure that the output directory does not overlap with the configured
input directories to prevent accidental replacement of source data.
```

# Cell 5 — Python

```python
# ============================================================
# OUTPUT PATH AND IDENTIFIER VALIDATION
# ============================================================

# ------------------------------------------------------------
# Validate database and table identifiers
# ------------------------------------------------------------

# Ensure the database name contains only supported characters.
if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", database):
    raise ValueError(
        f"Invalid database name: {database}"
    )

# Ensure the table belongs to the configured database.
# Expected format: database_name.table_name
if not re.fullmatch(
    re.escape(database) + r"\.[A-Za-z_][A-Za-z0-9_]*",
    table_name,
    re.IGNORECASE
):
    raise ValueError(
        f"Invalid fully qualified table name: {table_name}"
    )

# Add backticks around each SQL identifier.
# Example: ddz.recommendations becomes `ddz`.`recommendations`
table_id = ".".join(
    f"`{part}`" for part in table_name.split(".")
)


# ------------------------------------------------------------
# Validate ADLS paths
# ------------------------------------------------------------

def check_path(path):
    """
    Validate and normalize an ADLS Gen2 directory path.
    """

    # Remove whitespace and trailing slashes.
    path = path.strip().rstrip("/")

    # Require an absolute ADLS path containing a dedicated directory.
    # Prevent writing directly into the container root.
    if not re.fullmatch(
        r"abfss://[\w-]+@[\w.-]+/[\w ./=-]+",
        path
    ):
        raise ValueError(
            f"Invalid ADLS directory path: {path}"
        )

    # Reject ambiguous directory segments.
    if any(
        part in ("", ".", "..")
        for part in path.split("/")[3:]
    ):
        raise ValueError(
            f"Ambiguous ADLS directory path: {path}"
        )

    # Return the validated and normalized path.
    return path


# Validate the destination directory.
output_path = check_path(output_path)


# ------------------------------------------------------------
# Prevent input/output directory overlap
# ------------------------------------------------------------

# Iterate through the source directories configured in section 14.1.
for source_path in INPUT_PATHS:

    # Normalize and validate the source directory.
    source_path = check_path(source_path)

    # Detect identical directories and parent/child relationships.
    if (
        output_path == source_path
        or output_path.startswith(source_path + "/")
        or source_path.startswith(output_path + "/")
    ):
        raise ValueError(
            f"Output directory overlaps an input directory: {source_path}"
        )

# Inform the user if no input paths were provided.
if not INPUT_PATHS:
    print(
        "[WARNING] No input paths configured. "
        "Input/output overlap validation was skipped."
    )

# Confirm successful validation.
print("[SUCCESS] Output path and identifiers validated.")
```

# Cell 6 — Markdown

```markdown
## 14.3. Output data quality validation

Validate the recommendation dataset before replacing the previous
output snapshot.

The validation covers:

- Valid recommendation ranks between 1 and 5.
- Unique customer and recommendation rank combinations.
- Expected output column names and ordering.
- Non-empty output dataset.
- Unique and non-null customer identifiers.
- Consistency of model version, batch identifier and execution timestamp.
- Recommendation coverage per customer.

Customers with fewer than five populated recommendations are reported
for monitoring purposes.
```

# Cell 7 — Python

```python
# ============================================================
# RECOMMENDATION RANK VALIDATION
# ============================================================

# Group the original long-format recommendations by customer and rank.
# Each customer should have at most one record per ranking position.
recommendation_slots = (
    final_output_long_df
    .groupBy(
        CUSTOMER_KEY,
        "recommendation_rank"
    )
    .count()
)

# Reference the recommendation ranking column.
rank = F.col("recommendation_rank")

# Identify invalid recommendation records.
invalid_slots = recommendation_slots.filter(

    # Reject missing customer identifiers.
    F.col(CUSTOMER_KEY).isNull()

    # Reject missing recommendation ranks.
    | rank.isNull()

    # Reject recommendation ranks outside the expected range.
    | ~rank.isin(RANKS)

    # Reject multiple recommendations occupying the same rank.
    | (F.col("count") > 1)
)

# Stop execution if any invalid recommendation combination exists.
# limit(1) is sufficient because we only need to detect an error.
if invalid_slots.limit(1).count() > 0:
    raise ValueError(
        "Invalid customer identifiers, recommendation ranks "
        "or duplicate customer/rank combinations detected."
    )

print("[SUCCESS] Recommendation ranks validated.")


# ============================================================
# EXPECTED OUTPUT SCHEMA
# ============================================================

# Define the six attributes associated with each recommendation.
rank_fields = [
    "recommended_product",
    "recommendation_likelihood",
    "reason_code",
    "recommendation_explanation",
    "buying_reason",
    "agent_conversation_starter"
]

# Build the expected ordered output column list.
expected_columns = (

    # Customer information.
    [
        CUSTOMER_KEY,
        "scoring_date",
        "current_product"
    ]

    # Generate the six recommendation fields for each of the five ranks.
    + [
        f"{field}_{position}"
        for position in RANKS
        for field in rank_fields
    ]

    # Model execution and batch metadata.
    + [
        "model_version",
        "batch_id",
        "record_created_timestamp"
    ]
)

# Store the original DataFrame column names and data types.
# These will be compared against the persisted output later.
expected_types = final_output_df.dtypes

print(f"[INFO] Expected output columns: {len(expected_columns)}")
```

I've separated the validation logic into two Python cells because the following function will be reused after writing the Parquet and registering the table.

# Cell 8 — Python

```python
# ============================================================
# CUSTOMER AND OUTPUT DATA VALIDATION
# ============================================================

def validate_rows(df, label):
    """
    Validate the flattened recommendation dataset and return
    the total number of customer records.

    Parameters
    ----------
    df : PySpark DataFrame
        Dataset to validate.

    label : str
        Dataset description used in validation messages.
    """

    # --------------------------------------------------------
    # Validate column names and ordering
    # --------------------------------------------------------

    # Compare the actual columns against the expected 36 columns.
    # This also detects missing, duplicated or incorrectly named columns.
    if df.columns != expected_columns:
        raise ValueError(
            f"{label} does not match the expected output schema. "
            "Check column names and ordering."
        )


    # --------------------------------------------------------
    # Validate model execution metadata
    # --------------------------------------------------------

    # Identify records that do not belong to the current execution.
    wrong_run = (

        # Validate the model version.
        ~F.col("model_version").eqNullSafe(
            F.lit(str(MODEL_VERSION))
        )

        # Validate the batch identifier.
        | ~F.col("batch_id").eqNullSafe(
            F.lit(str(BATCH_ID))
        )

        # Reject missing execution timestamps.
        | F.col("record_created_timestamp").isNull()

        # Validate the execution timestamp using the same cast
        # applied when generating final_output_long_df.
        | ~F.col("record_created_timestamp").eqNullSafe(
            F.lit(str(RUN_TIMESTAMP_UTC)).cast("timestamp")
        )
    )


    # --------------------------------------------------------
    # Calculate recommendation coverage
    # --------------------------------------------------------

    # Count how many recommendation product columns are populated
    # for each customer.
    filled_recommendations = sum(
        F.col(f"recommended_product_{i}")
        .isNotNull()
        .cast("int")
        for i in RANKS
    )


    # --------------------------------------------------------
    # Calculate validation metrics
    # --------------------------------------------------------

    # Calculate multiple validation metrics in a single Spark action.
    stats = df.agg(

        # Total number of output records.
        F.count("*").alias("rows"),

        # Number of records containing a non-null customer identifier.
        F.count(CUSTOMER_KEY).alias("known_ids"),

        # Number of distinct customers.
        F.countDistinct(CUSTOMER_KEY).alias("customers"),

        # Number of records with incorrect execution metadata.
        F.count(
            F.when(wrong_run, 1)
        ).alias("wrong_run"),

        # Number of customers with fewer than five recommendations.
        F.count(
            F.when(filled_recommendations < 5, 1)
        ).alias("partial")

    ).first()


    # --------------------------------------------------------
    # Validate calculated metrics
    # --------------------------------------------------------

    # Prevent an empty dataset from replacing the previous snapshot.
    if stats.rows == 0:
        raise ValueError(
            f"{label} is empty."
        )

    # Ensure every record has a customer identifier.
    if stats.known_ids != stats.rows:
        raise ValueError(
            f"{label} contains "
            f"{stats.rows - stats.known_ids:,} null customer identifiers."
        )

    # Ensure each customer appears only once.
    if stats.customers != stats.rows:
        raise ValueError(
            f"{label} contains "
            f"{stats.rows - stats.customers:,} extra customer records."
        )

    # Ensure all records correspond to the current execution.
    if stats.wrong_run > 0:
        raise ValueError(
            f"{label} contains {stats.wrong_run:,} records "
            "with inconsistent execution metadata."
        )


    # --------------------------------------------------------
    # Log validation results
    # --------------------------------------------------------

    # Display aggregated data quality metrics.
    print(f"[SUCCESS] {label} validated.")
    print(f"Total records: {stats.rows:,}")
    print(f"Unique customers: {stats.customers:,}")
    print(f"Customers with fewer than 5 recommendations: {stats.partial:,}")

    # Return the row count for subsequent reconciliation.
    return stats.rows


# ------------------------------------------------------------
# Execute pre-write validation
# ------------------------------------------------------------

# Validate the final recommendation DataFrame before publishing.
expected_rows = validate_rows(
    final_output_df,
    "Final recommendation dataset"
)
```

Notice that this function replaces your existing duplicate customer validation and additionally checks the execution metadata, null identifiers and recommendation coverage.

# Cell 9 — Markdown

```markdown
## 14.4. Spark database and external table validation

Ensure that the target database exists in the Spark catalog.

When the output table already exists, validate its table type,
storage provider, physical location and registered schema before
replacing the underlying Parquet dataset.
```

# Cell 10 — Python

```python
# ============================================================
# DATABASE VALIDATION
# ============================================================

# Create the Spark database if it does not already exist.
# Existing databases remain unchanged.
spark.sql(
    f"CREATE DATABASE IF NOT EXISTS `{database}`"
)

print(f"[SUCCESS] Database available: {database}")


# ============================================================
# EXTERNAL TABLE VALIDATION
# ============================================================

def check_table():
    """
    Validate the registered external table metadata against
    the configured output destination and expected schema.
    """

    # Retrieve the table schema and extended catalog information.
    details = spark.sql(
        f"DESCRIBE TABLE EXTENDED {table_id}"
    ).collect()

    # Initialize a dictionary to store table metadata.
    metadata = {}

    # Track when the detailed table information section begins.
    in_details = False

    # Iterate through the metadata returned by Spark.
    for row in details:

        # Retrieve the metadata property name.
        name = (row[0] or "").strip()

        # Identify the beginning of the table metadata section.
        if name.startswith("# Detailed Table Information"):
            in_details = True

        # Store the metadata property and its associated value.
        elif in_details:
            metadata[name] = (row[1] or "").strip()


    # --------------------------------------------------------
    # Validate table type
    # --------------------------------------------------------

    # Ensure the registered object is an external table.
    if metadata.get("Type", "").upper() != "EXTERNAL":
        raise ValueError(
            f"Expected an external table: {table_name}"
        )


    # --------------------------------------------------------
    # Validate storage format
    # --------------------------------------------------------

    # Ensure the table uses the Parquet storage provider.
    if metadata.get("Provider", "").lower() != "parquet":
        raise ValueError(
            f"Expected a Parquet table: {table_name}"
        )


    # --------------------------------------------------------
    # Validate physical storage location
    # --------------------------------------------------------

    # Retrieve the ADLS directory registered in the Spark catalog.
    registered_location = metadata.get(
        "Location", ""
    ).rstrip("/")

    # Ensure the registered table points to the intended ADLS directory.
    if registered_location != output_path:
        raise ValueError(
            "External table location mismatch. "
            f"Expected: {output_path}. "
            f"Registered: {registered_location}."
        )


    # --------------------------------------------------------
    # Validate registered schema
    # --------------------------------------------------------

    # Retrieve the registered table column names and data types.
    registered_types = spark.table(table_id).dtypes

    # Prevent overwriting data when the existing table schema differs.
    if registered_types != expected_types:
        raise ValueError(
            f"Schema mismatch detected for {table_name}. "
            "Review the existing table schema before publishing."
        )


# ------------------------------------------------------------
# Execute external table validation
# ------------------------------------------------------------

# Check whether the output table is already registered.
table_exists = spark.catalog.tableExists(table_name)

if table_exists:

    # Validate the existing table before performing the overwrite.
    check_table()

    print(f"[SUCCESS] Existing table validated: {table_name}")

else:

    # The table will be registered after the Parquet write succeeds.
    print(f"[INFO] Table will be created: {table_name}")
```

# Cell 11 — Markdown

```markdown
## 14.5. Write Parquet data to ADLS

Persist the validated recommendation dataset to the configured ADLS
output directory using Parquet format.

The existing snapshot is replaced using overwrite mode. The number
of output files is controlled by the single-file configuration.

The write operation represents a full replacement of the published
recommendation dataset and does not provide automatic rollback.
```

# Cell 12 — Python

```python
# ============================================================
# WRITE PARQUET DATA
# ============================================================

# Reduce the DataFrame to one partition when a single file is required.
# Otherwise, preserve the existing Spark partitions.
write_df = (
    final_output_df.coalesce(1)
    if SINGLE_FILE
    else final_output_df
)


# ------------------------------------------------------------
# Persist the recommendation dataset
# ------------------------------------------------------------

(
    write_df

    # Initialize the Spark DataFrameWriter.
    .write

    # Replace the existing dataset in the destination directory.
    .mode("overwrite")

    # Execute the physical write operation using Parquet format.
    .parquet(output_path)
)


# Confirm that the physical write operation completed successfully.
print("[SUCCESS] Recommendation dataset written to ADLS.")
print(f"Output path: {output_path}")
print(f"Expected records: {expected_rows:,}")
```

This is the equivalent of your original section 14, with the unnecessary Delta and schema overwrite options removed.

**This is the cell that physically replaces your previous data.**

# Cell 13 — Markdown

```markdown
## 14.6. Create or refresh the external table

Register the published Parquet dataset as an external table in the
Spark catalog.

If the table does not exist, create it using the configured ADLS
location and infer its schema from the Parquet files.

If the table already exists, refresh its cached information to
reflect the newly published dataset.
```

# Cell 14 — Python

```python
# ============================================================
# CREATE OR REFRESH EXTERNAL TABLE
# ============================================================

# Check whether the external table exists in the Spark catalog.
if not spark.catalog.tableExists(table_name):

    # --------------------------------------------------------
    # Create the external table
    # --------------------------------------------------------

    # Register the table using the existing Parquet files.
    # CREATE TABLE defines the catalog entry.
    # USING PARQUET defines the storage format.
    # LOCATION defines the physical ADLS directory.
    spark.sql(
        f"""
        CREATE TABLE {table_id}
        USING PARQUET
        LOCATION '{output_path}'
        """
    )

    # Confirm successful table registration.
    print(f"[SUCCESS] External table created: {table_name}")

else:

    # --------------------------------------------------------
    # Refresh the existing table
    # --------------------------------------------------------

    # Invalidate cached table data and metadata so Spark can
    # access the newly written Parquet files.
    spark.catalog.refreshTable(table_name)

    # Confirm successful table refresh.
    print(f"[SUCCESS] External table refreshed: {table_name}")
```

This is where you register your dataset as a persistent external table. The physical data remains in the ADLS directory written by the previous cell.

# Cell 15 — Markdown

```markdown
## 14.7. Post-write validation and reconciliation

Read the published dataset from both the physical Parquet directory
and the registered Spark table.

Verify that the persisted schema, customer identifiers, execution
metadata and total record count remain consistent with the original
recommendation dataset.

Raise an exception if any reconciliation check fails.
```

# Cell 16 — Python

```python
# ============================================================
# POST-WRITE DATA VALIDATION
# ============================================================

# ------------------------------------------------------------
# Validate physical Parquet schema
# ------------------------------------------------------------

# Read the dataset directly from its physical ADLS location.
parquet_df = spark.read.parquet(output_path)

# Compare the persisted column names, order and data types
# against the original recommendation DataFrame.
if parquet_df.dtypes != expected_types:
    raise RuntimeError(
        "The persisted Parquet schema does not match "
        "the original recommendation schema."
    )

print("[SUCCESS] Parquet schema validated.")


# ------------------------------------------------------------
# Validate external table metadata
# ------------------------------------------------------------

# Reuse the validation function defined in section 14.4.
# This also validates newly created external tables.
check_table()

print("[SUCCESS] External table metadata validated.")


# ------------------------------------------------------------
# Read the registered external table
# ------------------------------------------------------------

# Retrieve the published recommendations through the Spark catalog.
# This reproduces how downstream Spark consumers access the dataset.
written_df = spark.table(table_id)


# ------------------------------------------------------------
# Validate published customer records
# ------------------------------------------------------------

# Reuse the same data quality checks applied before the write.
# Store the actual number of published records.
written_rows = validate_rows(
    written_df,
    "Published recommendation dataset"
)


# ------------------------------------------------------------
# Reconcile input and output record counts
# ------------------------------------------------------------

# Ensure that the published record count matches the original count.
if written_rows != expected_rows:
    raise RuntimeError(
        "Output reconciliation failed. "
        f"Expected {expected_rows:,} records, "
        f"found {written_rows:,} records."
    )


# ------------------------------------------------------------
# Publication summary
# ------------------------------------------------------------

# Display the final publication and reconciliation results.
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
```

# Cell 17 — Markdown

```markdown
## 14.8. Output schema and data inspection

Display the final registered table schema for verification and
documentation purposes.

Optionally display a limited sample of the published recommendation
records during development and testing.
```

# Cell 18 — Python

```python
# ============================================================
# OUTPUT SCHEMA INSPECTION
# ============================================================

# Retrieve the column names and data types from the published table.
output_schema = written_df.dtypes

# Convert the schema information into a two-column Spark DataFrame.
schema_df = spark.createDataFrame(
    output_schema,
    ["column_name", "data_type"]
)

# Display the final output schema in the Synapse notebook.
display(schema_df)
```

# Cell 19 — Python

```python
# ============================================================
# OUTPUT DATA PREVIEW
# ============================================================

# Display customer records only when explicitly enabled.
if SHOW_SAMPLE:

    # Retrieve a maximum of ten published recommendation records.
    display(written_df.limit(10))
```

---

## Final notebook structure

Once copied, your notebook outline should look like this:

| Section | Responsibility |
|---|---|
| **13. Previous section** | Generate and flatten recommendations |
| **14. Write output** | Publish recommendations |
| 14.1. Output configuration | Configure destination and settings |
| 14.2. Output path and identifier validation | Protect storage destinations |
| 14.3. Output data quality validation | Validate customers, ranks and metadata |
| 14.4. Spark database and external table validation | Verify catalog configuration |
| 14.5. Write Parquet data to ADLS | Persist physical data |
| 14.6. Create or refresh the external table | Register the dataset |
| 14.7. Post-write validation and reconciliation | Verify published data |
| 14.8. Output schema and data inspection | Inspect results |

## Before executing

Make sure these variables from your previous sections are defined.

| Variable | Expected content |
|---|---|
| `final_output_long_df` | Original ranked recommendations |
| `final_output_df` | Flattened 36-column recommendations |
| `DDZ_DATABASE` | Spark database name |
| `FULL_OUTPUT_TABLE` | `database_name.table_name` |
| `OUTPUT_ADLS_PATH` | Absolute `abfss://` output directory |
| `MODEL_VERSION` | Current model version |
| `BATCH_ID` | Current execution identifier |
| `RUN_TIMESTAMP_UTC` | Current execution timestamp |

I've preserved your single-file requirement and full snapshot overwrite strategy. The underlying logic was tested locally with Spark 3.5.5 and synthetic data. Your actual Synapse catalog configuration and storage permissions still need verification.

**For your first execution, I recommend running through section 14.4 first.** That will let you verify the output configuration, recommendation quality and existing catalog metadata before section 14.5 replaces any Parquet data.
