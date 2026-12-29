# Extract Existing STT Classification Results for Stakeholder Presentation

## References

- ML experiments notebook: [INSERT FILE]
- ML-only notebook: [INSERT FILE]
- LLM-only notebook: [INSERT FILE]
- Hybrid notebook: [INSERT FILE]
- Existing experiment outputs directory: [INSERT IF AVAILABLE]

# 1. Objective

Collect the existing evaluation results, tables and charts required to prepare a concise stakeholder presentation explaining:

1. Dataset limitations and category imbalance.
2. Standalone ML performance.
3. Classification strengths and weaknesses.
4. Confidence-based hybrid routing.
5. Projected hybrid performance.
6. Current LLM evaluation limitations.

Prioritize reusing existing results.

This is an evidence extraction and reporting task.

# 2. IMPORTANT — Check existing results first

Before generating anything:

- Inspect existing notebook outputs.
- Inspect existing evaluation cells.
- Inspect existing CSV, JSON, Excel, Parquet and chart exports.
- Inspect saved experiment results and existing predictions.
- Identify which requested metrics, tables and charts are already available.
- Verify that existing results correspond to the latest selected models and configurations.

For each requested output:

1. Reuse an existing exported artifact if available.
2. Otherwise, export the existing notebook output or dataframe.
3. If only the underlying predictions are available, calculate the missing metrics using those predictions.
4. Only generate a new chart when an equivalent chart does not already exist.

Do not regenerate equivalent results unnecessarily.

Do not:

- Retrain ML models.
- Repeat ML experiments.
- Reoptimize thresholds.
- Execute LLM requests.
- Rerun entire notebooks.
- Modify existing pipelines.
- Change model configurations.
- Change data preparation.
- Introduce new dependencies.
- Generate unnecessary evaluation metrics.

Prefer extracting existing results without editing notebooks.

If necessary, append minimal export or evaluation cells without modifying existing implementation cells.

If required data is unavailable, report what is missing instead of recreating the entire pipeline.

# 3. Evaluation methodology

Use TEST results exclusively for reporting final model performance.

Use the configurations previously selected on VALIDATION.

Do not use TEST to select models or optimize thresholds.

Do not mix VALIDATION and TEST performance in presentation tables or charts.

The presentation should communicate results using a single evaluation population.

Dataset overview statistics can use the complete dataset and TRAIN distribution where relevant. Clearly identify the population used.

Keep experiment selection evidence available separately as technical supporting information.

# 4. Dataset evidence

## D1 — Dataset overview

Export a compact table containing:

- Total available transcripts.
- Total expected intent categories.
- Number of categories with observations.
- Number of categories with zero observations.
- Number of categories with 1–4 observations.
- Number of categories with fewer than five observations, including zero.
- Number of evaluated TEST transcripts.

Use the complete intent taxonomy to identify missing categories.

Verify the previously observed 35 categories with fewer than five calls and nine categories with no calls.

Avoid double counting.

## D2 — Category distribution

Export the existing category distribution chart.

Prefer a sorted bar chart showing the number of transcripts per intent.

Highlight scarce and missing categories.

## D3 — Data availability by category

Export a summary table:

| Available examples | Categories | Percentage of categories | Total calls |
|---|---|---|---|
| 0 | | | |
| 1–4 | | | |
| 5–10 | | | |
| 11–50 | | | |
| 51+ | | | |

Use TRAIN counts to describe learning-data availability and retain full dataset counts separately where available.

# 5. ML experiments and standalone evidence

## M1 — Selected model

Export a compact table describing:

- Selected ML model.
- Feature representation.
- Main hyperparameters.
- Classification target.
- Selection criterion.

Identify the existing selected configuration.

Do not repeat model selection.

## M2 — Standalone ML results

Export TEST results:

| Model | Evaluated calls | Correct | Incorrect | Accuracy | Macro F1 |
|---|---|---|---|---|---|

Verify the previously reported 62.92% TEST accuracy.

## M3 — Per-class performance

Export:

| Intent | Actual calls | Predicted calls | Correct | Incorrect by actual intent | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|

Use the existing classification report whenever available.

Clearly identify categories with insufficient evaluation support.

## M4 — Correct and incorrect predictions by category

Export a horizontal stacked bar chart grouped by actual intent.

- Green: correct predictions.
- Red: incorrect predictions.
- Show total calls.
- Annotate recall percentage.
- Sort by actual call volume.
- Show the 15 most frequent intents for presentation readability.

Use TEST predictions.

## M5 — Most frequent classification errors

Export the top 10 confusion pairs:

| Actual intent | Predicted intent | Errors | Percentage of total errors |
|---|---|---|---|

## M6 — Relationship between data availability and performance

Using existing TRAIN category frequencies and TEST predictions, export:

| Training examples per category | Categories evaluated | TEST calls | Correct | Accuracy |
|---|---|---|---|---|

Use these groups:

- 0
- 1–4
- 5–10
- 11–50
- 51+

Mark groups without TEST observations as unavailable.

Generate a simple bar chart only if sufficient observations exist.

This analysis should demonstrate whether lower training-data availability is associated with weaker classification performance.

# 6. Hybrid routing evidence

## H1 — Selected routing model

Export the existing selected configuration:

- ML model.
- Feature representation.
- Main hyperparameters.
- Confidence mechanism.
- Selected confidence threshold.

## H2 — Routing performance

Export the selected configuration's TEST results:

| Metric | Result |
|---|---|
| Total evaluated calls | |
| ML accepted calls | |
| LLM delegated calls | |
| ML coverage | |
| LLM delegation rate | |
| Selective accuracy | |
| Error capture rate | |

Definitions:

Coverage =
    accepted calls / total calls

Selective accuracy =
    correct accepted calls / accepted calls

Error capture rate =
    incorrect rejected calls / all incorrect ML predictions

Verify the previously reported approximately 15% coverage and 84.9% selective accuracy for the configuration selected under the 90% LLM assumption.

## H3 — Coverage vs selective accuracy

Export the existing coverage vs selective accuracy chart for the selected routing model.

Highlight the previously selected operating point.

If creating the chart from existing TEST predictions, keep the threshold fixed at the validation-selected value and use the curve exclusively for illustration.

Do not select a new threshold.

# 7. Hybrid projection evidence

## P1 — Projected performance comparison

Use previously selected configurations and corresponding TEST predictions.

Export:

| Assumed LLM accuracy | ML coverage | ML selective accuracy | Projected hybrid accuracy | Improvement in pp | Additional correct calls per 10K |
|---|---|---|---|---|---|

Include the existing assumptions:

- 80%
- 85%
- 90%
- 92.5%
- 95%
- 97.5%

Create a presentation-ready subset containing only 80%, 85% and 90%.

Verify the previously reported TEST projections:

- 80% LLM: approximately +3.20 pp.
- 85% LLM: approximately +0.58 pp.
- 90% LLM: approximately -0.76 pp.

Report discrepancies instead of overwriting measured results.

Use these formulas:

Projected hybrid accuracy =
    coverage × selective_accuracy
    + (1 - coverage) × assumed_llm_accuracy

Improvement =
    projected hybrid accuracy - assumed LLM accuracy

Additional correct calls per 10,000 =
    improvement × 10000

Preserve negative improvements.

## P2 — LLM-only vs projected hybrid

Export a grouped bar chart comparing:

- Assumed LLM-only accuracy.
- Projected hybrid accuracy.

Show the 80%, 85% and 90% scenarios.

Annotate the improvement or deterioration in percentage points.

## P3 — Coverage impact

Export existing projected hybrid accuracy vs ML coverage charts for the 80% and 90% assumptions, if available.

Include:

- LLM-only baseline.
- Previously selected operating point.
- Projected hybrid accuracy.
- Regions of improvement and deterioration.

Do not reoptimize configurations using TEST.

# 8. LLM execution diagnostics

## L1 — Current LLM execution quality

Extract the existing execution information:

- Expected transcripts.
- Requests attempted.
- Successful requests.
- Failed requests.
- Valid predictions.
- Missing predictions.
- Prediction completion rate.
- Accuracy among valid predictions.
- End-to-end accuracy including missing predictions as unsuccessful.

Reconcile the previously observed 201 failed requests and 327 missing predictions.

Do not assume these counts are mutually exclusive.

Explain whether the execution is sufficiently complete to support a reliable model comparison.

Keep this information as technical appendix evidence.

Do not execute additional LLM requests.

# 9. Export requirements

Create a dedicated folder named:

presentation_evidence/

Prefer a single Excel workbook named:

STT_Presentation_Evidence.xlsx

Include one clearly named worksheet per requested table using the corresponding identifiers.

Examples:

- D1_Dataset_Overview
- D3_Category_Distribution
- M1_Selected_Model
- M2_ML_Results
- M3_Per_Class
- M5_Confusion_Pairs
- M6_Data_Availability
- H1_Routing_Model
- H2_Routing_Results
- P1_Projections
- L1_LLM_Diagnostics

Include an Evidence_Index worksheet containing:

- Evidence identifier.
- Description.
- Source notebook or existing file.
- Source cell or dataframe, where identifiable.
- Evaluation population.
- Exported filename or worksheet.
- Whether the result was reused, exported or newly calculated.

Export charts as presentation-ready high-resolution PNG files where existing dependencies support it.

Use filenames such as:

- D2_Category_Distribution.png
- M4_Correct_Incorrect_By_Intent.png
- M6_Training_Data_vs_Accuracy.png
- H3_Coverage_vs_Accuracy.png
- P2_Projected_Hybrid_Comparison.png
- P3_Coverage_Impact.png

If Excel or PNG export requires unavailable dependencies, use existing supported formats such as CSV and HTML.

Preserve existing valid exported artifacts.

Do not include raw transcripts, personal information or customer identifiers.

# 10. Final response

At completion, provide a concise table:

| Evidence ID | Description | Status | Exact file path or worksheet |
|---|---|---|---|

Use the following statuses:

- Existing artifact reused.
- Existing result exported.
- Calculated from existing predictions.
- Unavailable.

Provide the exact absolute path of the presentation_evidence directory and Excel workbook.

Confirm which files I should provide to the presentation generation agent.

Do not generate the presentation yet.

Prioritize existing evidence, minimal computation and fast execution.