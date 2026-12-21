Refactor the existing notebook's analysis sections to make
them simpler, more business-oriented and useful for model
selection and future experiment benchmarking.

IMPORTANT:
- Preserve all original cells created by my colleague exactly
  as they are, including data loading, grouped splitting,
  model training, model selection and blind TEST evaluation.
- Preserve my optional dataset filtering cell.
- Remove the previously added analysis cells, including
  redundant charts, tables, helper functions and metrics.
- Replace them with the following analysis sections.
- Use only VALIDATION predictions for development analysis.
- Insert the new sections before the original blind TEST cells.
- Do not retrain models or implement an actual LLM fallback.
- Use the existing best_model and calculate prediction
  probabilities only once.

The business objective is to maximize the percentage of
conversations automatically classified by our inexpensive
model while maintaining high accuracy and minimizing the
number of conversations requiring an LLM fallback.

# 1. Baseline performance overview

Generate a compact summary table containing:

- Total training samples
- Total validation samples
- Number of trained categories
- Number of categories represented in validation
- Correct predictions
- Incorrect predictions
- Overall accuracy
- Macro F1 over observed classes
- Weighted F1
- Majority-class baseline accuracy

Include an additional table showing the number of categories,
training samples, validation samples and validation accuracy
grouped by training samples per ID:

1–5, 6–10, 11–20, 21–50, 51–100 and 101+.

# 2. Classification errors and improvement opportunities

Generate a per-ID performance table containing:

- ID1
- Training samples
- Validation samples (Support)
- Total predictions for this ID
- Correct predictions (TP)
- Incorrectly assigned to this ID (FP)
- Incorrectly assigned to other IDs (FN)
- Precision %
- Recall %
- F1 %

Sort by the highest number of missed predictions.

Generate another table ranking the most frequent confusion
pairs containing:

- Actual ID
- Predicted ID
- Training samples for each ID
- Training sample-size band for each ID
- Number of errors
- Percentage of all errors
- Maximum potential accuracy improvement in percentage points
- Cumulative percentage of errors

Generate a filtered confusion matrix showing only the IDs
involved in the 10 most frequent confusion pairs.

# 3. Prediction reliability and acceptance thresholds

Calculate two independent reliability metrics:

- Maximum prediction score (Top-1 score)
- Prediction margin (Top-1 score minus Top-2 score)

For each metric, generate a cumulative threshold table.

A threshold of 0.60 must include ALL predictions with
a score greater than or equal to 0.60, rather than only
predictions within an individual score interval.

Include:

- Acceptance threshold
- Accepted predictions
- Correctly accepted predictions
- Incorrectly accepted predictions
- Selective accuracy %
- Selective risk %
- Coverage %
- Conversations redirected to LLM
- LLM fallback %
- Error capture rate %
- Correct predictions unnecessarily redirected

Display thresholds in increments of 0.05 and calculate
all unique thresholds internally for optimal selection.

Generate two charts:

1. Acceptance threshold vs selective accuracy, coverage
   and selective risk, separately for each strategy.
2. Risk-coverage curve comparing both strategies.

# 4. Optimal acceptance threshold and model benchmarking

Generate a summary table identifying the maximum achievable
coverage at each of these minimum selective accuracy targets:

- 85%
- 90%
- 95%
- 98%

For both maximum prediction score and prediction margin,
include:

- Acceptance strategy
- Required accuracy
- Selected threshold
- Achieved selective accuracy
- Selective risk
- Coverage
- Accepted predictions
- Incorrectly accepted predictions
- LLM fallback percentage
- Error capture rate

Include an editable minimum accepted sample count of 30
for exploratory threshold selection.

If no threshold satisfies the requirements, explicitly
indicate that no qualifying threshold exists.

Make this table reusable for comparing future models.

# 5. Selected threshold and fallback effectiveness

Allow me to manually configure:

ACCEPTANCE_STRATEGY = "margin"  # or "max_score"
ACCEPTANCE_THRESHOLD = 0.30

Generate an error detection confusion matrix with:

- TP: Incorrect predictions redirected to the LLM.
- FP: Correct predictions redirected to the LLM.
- TN: Correct predictions accepted locally.
- FN: Incorrect predictions accepted locally.

Display it as an annotated 2x2 heatmap with descriptive
labels and appropriate colors.

Generate a summary table containing:

- Selective accuracy %
- Selective risk %
- Coverage %
- LLM fallback %
- Error capture rate %
- Error detection precision %
- Undetected errors across all conversations %
- Unnecessary LLM requests

# 6. Remaining errors after fallback

Investigate only predictions accepted locally using
the selected threshold.

Generate a per-ID table containing:

- ID1
- Original predictions
- Accepted predictions
- Rejected predictions
- Correctly accepted predictions (TP)
- Incorrectly accepted predictions (FP)
- Accepted conversations incorrectly assigned elsewhere (FN)
- Accepted precision %
- Accepted recall %
- Accepted F1 %

Generate an additional confusion-pair comparison table:

- Actual ID
- Predicted ID
- Original errors
- Errors redirected to LLM
- Remaining undetected errors
- Error capture rate per pair

Sort by remaining undetected errors.

# 7. Business impact summary

Create a final executive summary table containing:

- Original model accuracy
- Automated classification accuracy
- Percentage of workload automated
- Percentage of workload requiring LLM
- Percentage of original classification errors detected
- Percentage of undetected errors across all conversations
- Estimated reduction in LLM requests

Include an editable business volume:

DAILY_CONVERSATIONS = 10000

Calculate the projected daily number of:

- Automatically classified conversations
- Correctly classified local conversations
- Incorrectly classified local conversations
- Conversations requiring LLM processing
- LLM requests avoided

Do not assume that the LLM will correctly classify every
rejected conversation. Do not claim final hybrid accuracy
or actual financial savings without measured LLM results.

# General implementation requirements

- Keep the notebook minimal, readable and easy to modify.
- Avoid unnecessary abstractions and duplicated calculations.
- Use pandas, NumPy, scikit-learn and Matplotlib.
- Use descriptive column names and readable charts.
- Display percentages rounded to two decimal places.
- Keep full numerical precision internally.
- Clearly distinguish counts from percentages.
- Handle zero denominators and empty results gracefully.
- Treat prediction scores as uncalibrated.
- Flag results based on insufficient sample sizes.
- If the optional dataset filter is enabled, clearly state
  that coverage and accuracy apply only to retained IDs.

Before each analysis, add a short Markdown cell explaining:

1. What the analysis measures.
2. Why it is useful.
3. How the main metrics are calculated in simple language.
4. What decisions I can make based on the results.

Every chart and table should have a clear analytical purpose.
Avoid generating additional exploratory charts or redundant
tables outside these requirements.