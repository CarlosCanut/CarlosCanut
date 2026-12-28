# STT Classification — Experiments, Optimization and Final Evaluation

## Reference files

- ML experiments notebook: [INSERT FILE]
- ML-only notebook: [INSERT FILE]
- LLM-only notebook: [INSERT FILE]
- Hybrid ML + LLM notebook: [INSERT FILE]

# 1. Objective

Update the four existing notebooks to evaluate and compare three classification architectures:

1. Standalone ML classification.
2. Standalone LLM classification.
3. Hybrid ML + LLM classification.

Evaluate hybrid performance under two scenarios:

- Actual performance using existing GPT-5-mini predictions.
- Projected performance assuming 90% LLM accuracy, based on the business team's previous evaluation of 100 transcripts.

Cost is currently not a constraint. Optimize classification quality, reliability and measurable business improvements.

The experiments notebook must become the single source of truth for ML model selection. The other notebooks must use the winning configurations for inference and final evaluation.

Keep the implementation minimal, efficient and focused on experiment selection and presentation-ready results.

Do not create dashboards, interactive simulations, widgets, unnecessary calculations or additional notebooks.

# 2. General requirements

- Update the existing notebooks directly.
- Preserve existing data loading, cleaning, masking, labels and dataset splits.
- Reuse existing code, predictions and functionality wherever possible.
- Run ML experiments exclusively in the experiments notebook.
- Avoid repeated training, inference and LLM requests.
- Use consistent metric definitions across all notebooks.
- Use Plotly for clean, presentation-ready visualizations.
- Format results consistently using percentages, percentage points and normalized counts per 10,000 calls.
- Remove obsolete or duplicated evaluation sections.
- Keep code minimal, readable and reproducible.
- Never expose sensitive transcript information in evaluation outputs.

## Notebook documentation

Add a concise Markdown header to each notebook explaining:

- What business question we are answering.
- What technical approach we are using.
- Why we are using this approach.
- Which metrics we are evaluating and why.
- How the best configuration is selected.
- What conclusions we expect to obtain.

Before each evaluation section, add a short Markdown cell explaining the metrics, relevant formulas and how to interpret the results in business terms.

# 3. Experimental integrity

Preserve the existing TRAIN, VALIDATION and TEST methodology.

- TRAIN: model training and permitted calibration.
- VALIDATION: experiment comparison, model selection and threshold optimization.
- TEST: final independent evaluation.

Never select models or thresholds using TEST results.

Freeze selected configurations before final TEST evaluation.

Ensure all architectures evaluate the same eligible transcripts using consistent labels and unique identifiers.

Validate dataset alignment, duplicate identifiers, missing predictions and joins.

If actual LLM predictions are only available on TEST:

- Optimize projected hybrid configurations using VALIDATION ML predictions.
- Use the projected 90% winner as the predefined routing candidate for actual hybrid evaluation.
- Treat any actual threshold analysis on TEST as exploratory.
- Explicitly distinguish exploratory findings from validated configurations.
- Do not execute additional LLM requests on VALIDATION without authorization.

Handle undefined metrics appropriately and always report sample sizes.

# 4. ML experiments notebook

Run all existing ML experiments and independently identify:

1. Best standalone ML model.
2. Best hybrid ML model using actual LLM performance, when validation predictions are available.
3. Best hybrid ML model assuming 90% LLM performance.

Do not assume the same model or configuration will win all three objectives.

Include the ML approaches currently implemented in the ML-only and hybrid notebooks as baselines.

## 4.1. Standalone ML comparison

Evaluate every existing ML experiment on VALIDATION.

Generate a ranked comparison table:

| Experiment | Model | Features | Accuracy | Macro F1 | Weighted F1 | Correct | Incorrect | Errors per 10K |
|---|---|---|---|---|---|---|---|---|

Select the best standalone model using:

1. Highest overall accuracy.
2. Highest macro F1 as a tie-breaker.
3. Per-class performance to identify critical weaknesses.
4. Weighted F1 as a supporting metric.

Respect any existing business-defined requirements for critical intents.

Generate a Plotly grouped bar chart comparing accuracy, macro F1 and weighted F1 across experiments.

## 4.2. Selective classification and routing comparison

For every ML experiment, sweep the existing confidence or margin thresholds using efficient cumulative calculations.

Evaluate cumulative acceptance thresholds across the complete achievable coverage range.

Include 0% and 100% coverage.

Calculate:

- Coverage = accepted calls / total calls.
- Selective accuracy = correct accepted calls / accepted calls.
- Selective risk = incorrect accepted calls / accepted calls.
- Error capture rate = incorrect rejected calls / total incorrect ML predictions.

Generate the following comparison tables.

### Table A — Coverage at fixed selective accuracy

Show maximum achievable coverage for each ML experiment at minimum selective accuracy targets of:

- 90%
- 93%
- 95%
- 97%
- 99%

### Table B — Reliability at fixed coverage

Show selective accuracy and error capture rate for each ML experiment at coverage targets of:

- 5%
- 10%
- 20%
- 30%
- 40%
- 50%
- 60%
- 80%
- 100%

Report the actual achievable coverage when confidence-score ties prevent exact targets.

Generate a Plotly line chart comparing selective accuracy against coverage for each ML experiment.

Compare models at equivalent operating points because raw confidence scores may differ between models.

Do not maximize selective accuracy or error capture rate independently.

## 4.3. Actual hybrid optimization

Using existing aligned ML and LLM validation predictions, evaluate every ML configuration and achievable confidence threshold.

Accept ML predictions when the confidence threshold is satisfied. Otherwise, use the existing LLM prediction.

Reuse cached LLM predictions across experiments and thresholds.

Calculate:

- ML model and configuration.
- Confidence threshold.
- Coverage.
- Selective accuracy.
- Selective risk.
- Error capture rate.
- LLM-only accuracy.
- LLM accuracy on accepted calls.
- LLM accuracy on rejected calls.
- Corrections.
- Regressions.
- Net additional correct calls.
- Net additional correct calls per 10,000.
- Final hybrid accuracy.
- Accuracy improvement in percentage points.
- Final macro F1.
- Final weighted F1.

### Definitions

Correction:
An accepted ML prediction is correct while the LLM prediction is incorrect.

Regression:
An accepted ML prediction is incorrect while the LLM prediction is correct.

Net additional correct calls =
    corrections - regressions

Net additional correct calls per 10,000 =
    (corrections - regressions) / total calls × 10000

Hybrid accuracy =
    (correct accepted ML predictions +
    correct rejected-subset LLM predictions)
    / total calls

Accuracy improvement =
    hybrid accuracy - LLM-only accuracy

Verify mathematical consistency:

Hybrid accuracy - LLM-only accuracy =
    (corrections - regressions) / total calls

Generate a ranked table containing the best operating point for each experiment.

| Model | Threshold | Coverage | Selective accuracy | ECR | Corrections | Regressions | Net correct | LLM accuracy | Hybrid accuracy | Improvement |
|---|---|---|---|---|---|---|---|---|---|---|

Select the configuration maximizing actual hybrid accuracy, using macro F1 as a secondary selection criterion.

Include LLM-only classification at 0% ML coverage as a valid candidate.

If introducing ML provides no improvement, explicitly report that conclusion.

If actual LLM validation predictions are unavailable, follow Section 3.

## 4.4. Projected hybrid optimization

Define a configurable parameter:

PROJECTED_LLM_ACCURACY = 0.90

Use actual ML validation predictions and selective accuracy.

The central projection assumes that the hypothetical LLM maintains the same expected accuracy across ML confidence levels, including accepted and rejected subsets.

Calculate:

Projected hybrid accuracy =
    coverage × selective_accuracy
    + (1 - coverage) × projected_llm_accuracy

Projected improvement =
    coverage × (selective_accuracy - projected_llm_accuracy)

Projected additional correct calls =
    projected_improvement × total_calls

Projected additional correct calls per 10,000 =
    projected_improvement × 10000

Handle zero coverage explicitly by assigning the projected LLM-only accuracy.

Generate a ranked table containing the optimal operating point for each ML experiment.

| Model | Threshold | Coverage | Selective accuracy | ECR | Projected LLM accuracy | Projected hybrid accuracy | Improvement | Additional correct per 10K |
|---|---|---|---|---|---|---|---|---|

Select the configuration maximizing projected hybrid accuracy independently from the actual hybrid scenario.

Include 0% and 100% coverage.

Do not generate artificial LLM predictions.

Do not fabricate projected corrections, regressions, confusion matrices, precision, recall or F1 scores because aggregate LLM accuracy alone cannot determine these metrics.

## 4.5. Hybrid optimization charts

Generate two Plotly line charts.

### Chart A — Actual hybrid accuracy vs ML coverage

Generate when actual LLM validation predictions are available.

- X-axis: ML coverage from 0% to 100%.
- Y-axis: actual hybrid accuracy.
- One curve per ML experiment.
- Horizontal actual LLM-only accuracy baseline.
- Highlight the optimal operating point.
- Identify regions where ML improves or reduces performance.

### Chart B — Projected hybrid accuracy vs ML coverage

- X-axis: ML coverage from 0% to 100%.
- Y-axis: projected hybrid accuracy.
- One curve per ML experiment.
- Horizontal 90% LLM-only accuracy baseline.
- Highlight the optimal operating point.
- Identify regions where ML improves or reduces performance.

For both charts, distinguish:

1. The optimal operating point.
2. Where increasing ML coverage starts reducing performance.
3. Where hybrid performance falls below LLM-only performance.

Do not assume these points are identical or that every curve is monotonic.

Include hover information with model, threshold, coverage, selective accuracy and improvement.

Verify that:

- 0% coverage reproduces LLM-only accuracy.
- 100% coverage reproduces ML-only accuracy.

## 4.6. Sensitivity analysis

Evaluate the potential of the hybrid architecture under different hypothetical LLM accuracy scenarios.

Use configurable values:

PROJECTED_LLM_ACCURACIES = [
    0.80,
    0.85,
    0.90,
    0.925,
    0.95,
    0.975
]

Independently optimize the ML model and threshold for each assumed LLM accuracy using VALIDATION results.

Generate one summary table:

| LLM accuracy | Best ML model | Threshold | Coverage | Selective accuracy | Hybrid accuracy | Improvement | Additional correct per 10K |
|---|---|---|---|---|---|---|---|

Generate one Plotly figure with two subplots:

- Optimal ML coverage vs assumed LLM accuracy.
- Maximum projected improvement vs assumed LLM accuracy.

Explain how the potential contribution of ML changes as stronger LLMs become available.

## 4.7. Final experiment selection and model persistence

Generate a final summary table:

| Objective | Selected model | Configuration | Threshold | Coverage | Selective accuracy | Final validation accuracy |
|---|---|---|---|---|---|---|
| Standalone ML | | | | | | |
| Actual hybrid | | | | | | |
| Projected hybrid | | | | | | |

Save all selected configurations for downstream evaluation, including the sensitivity analysis winners.

Persist the required components:

- Trained model.
- Preprocessing pipeline.
- Feature engineering configuration.
- Vectorizer.
- Hyperparameters.
- Calibration mechanism, if applicable.
- Confidence calculation method.
- Selected threshold.
- Label mapping.
- Experiment identifier.
- Validation metrics.

Reuse shared artifacts when multiple configurations use the same trained model.

Use the existing project storage and serialization conventions.

Ensure the ML-only and hybrid notebooks automatically load the corresponding winning configurations whenever the experiments notebook is rerun.

Avoid manually hardcoding selected models, hyperparameters or thresholds in downstream notebooks.

# 5. ML-only classification notebook

The existing ML-only notebook currently implements a previously selected ML approach.

Update this notebook to use the best standalone ML configuration identified by the updated experiments notebook.

- Include the current approach as a baseline in the experiments.
- Replace the existing approach if a better configuration is identified on VALIDATION.
- Update preprocessing, feature engineering, vectorization, model architecture, calibration and hyperparameters as required to reproduce the winning configuration exactly.
- Load the saved winning pipeline and configuration.
- Remove obsolete model-specific code.
- Preserve existing data loading, splitting and output structure.

The ML-only notebook must automatically reflect the winning standalone configuration whenever experiments are rerun, without requiring manual model selection.

Do not repeat model experimentation or threshold optimization.

Evaluate the frozen winning configuration on all eligible TEST transcripts.

## 5.1. Overall results

Generate:

| Model | Total calls | Correct | Incorrect | Accuracy | Macro F1 | Weighted F1 | Errors per 10K |
|---|---|---|---|---|---|---|---|

## 5.2. Per-class results

Generate:

| Intent | Support | Predicted count | Precision | Recall | F1 | False positives | False negatives |
|---|---|---|---|---|---|---|---|

## 5.3. Visualizations

Generate:

- Filtered confusion matrix focusing on important errors.
- Horizontal bar chart showing the most frequent confusion pairs.

Save individual predictions, confidence scores and final metrics for consolidated comparison.

# 6. LLM-only classification notebook

Preserve the existing LLM implementation, prompting, masking and inference mechanisms.

Evaluate all eligible TEST transcripts.

Generate exactly the same overall results table, per-class table and visualizations as the ML-only notebook.

Additionally report:

- Failed requests.
- Invalid predictions.
- Missing predictions.
- Unknown intent IDs.
- Successful classification rate.

Do not silently exclude unsuccessful predictions from end-to-end evaluation.

Save individual predictions and final metrics using the existing unique call identifiers.

Make these predictions reusable by the hybrid notebook without additional LLM calls.

Treat actual LLM-only performance as the reference benchmark for evaluating the contribution of ML.

Keep the implementation modular so that a future approved LLM can replace GPT-5-mini without changing the evaluation methodology.

# 7. Hybrid classification notebook

The existing hybrid notebook may currently implement a previously selected ML model or routing threshold.

Update it to independently load the winning hybrid configurations and thresholds identified by the experiments notebook.

Do not assume the best standalone ML model is also the best routing model.

Replace existing hardcoded ML models, feature configurations and thresholds with the corresponding selected configurations.

Ensure the notebook automatically reflects updated experiment winners whenever the experiments notebook is rerun.

Load the existing LLM predictions and align them with the corresponding ML predictions.

Do not repeat model training, experiment selection, threshold optimization or unnecessary LLM inference.

Evaluate:

1. The frozen actual hybrid configuration, when available.
2. The frozen projected 90% hybrid configuration.
3. The actual performance of the projected configuration against the current LLM.
4. The frozen configurations selected for the remaining sensitivity scenarios.

## 7.1. Actual hybrid results

Generate the same overall classification and per-class tables as the standalone notebooks.

Additionally generate:

| Routing metric | Result |
|---|---|
| Selected ML model | |
| Confidence threshold | |
| ML coverage | |
| LLM coverage | |
| Accepted calls | |
| Rejected calls | |
| Selective accuracy | |
| Selective risk | |
| Error capture rate | |
| LLM accuracy on accepted calls | |
| LLM accuracy on rejected calls | |
| Corrections | |
| Regressions | |
| Net additional correct calls | |
| Additional correct calls per 10K | |
| LLM-only accuracy | |
| Hybrid accuracy | |
| Improvement in percentage points | |

Generate:

- Filtered confusion matrix.
- Plotly bar chart comparing corrections, regressions and net additional correct calls.
- Table showing which intents benefit most from ML intervention and which experience regressions.

## 7.2. Projected hybrid results

Evaluate the frozen configurations selected for each hypothetical LLM accuracy scenario on TEST without reoptimizing them.

Generate:

| Assumed LLM accuracy | Selected model | Threshold | Coverage | Selective accuracy | Projected hybrid accuracy | Improvement | Additional correct per 10K |
|---|---|---|---|---|---|---|---|

Highlight the 90% business benchmark.

Clearly distinguish projected results from measured results.

# 8. Final consolidated results for stakeholders

At the end of the hybrid notebook, consolidate the results from all three evaluation notebooks.

Create presentation-ready tables and charts suitable for a final management slide.

## 8.1. Actual measured performance

| Metric | Full ML | Full LLM | Hybrid |
|---|---|---|---|
| Model | | | |
| Accuracy | | | |
| Macro F1 | | | |
| Weighted F1 | | | |
| Correct calls | | | |
| Incorrect calls | | | |
| Errors per 10K | | | |
| ML coverage | | | |
| Selective accuracy | | | |
| Error capture rate | | | |
| Corrections | | | |
| Regressions | | | |
| Net additional correct calls | | | |
| Accuracy improvement vs LLM | | | |
| Additional correct calls per 10K | | | |

## 8.2. Projected future performance

| Metric | Full ML | Hypothetical LLM | Projected hybrid |
|---|---|---|---|
| Accuracy | | 90% | |
| Correct calls per 10K | | | |
| Errors per 10K | | | |
| ML coverage | | | |
| Selective accuracy | | | |
| Error capture rate | | | |
| Improvement vs LLM | | | |
| Additional correct calls per 10K | | | |

Use N/A for non-applicable metrics.

## 8.3. Final presentation charts

Generate three concise Plotly charts:

1. Grouped bar chart comparing actual accuracy, macro F1 and weighted F1 across all three architectures.

2. Bar chart comparing actual and projected errors per 10,000 calls for the corresponding architectures, clearly separating both scenarios.

3. Line chart showing LLM-only vs projected hybrid accuracy across all hypothetical LLM performance scenarios.

Use consistent colors, clear legends, direct value labels and descriptive titles.

Keep charts clean and suitable for inclusion in a PowerPoint presentation.

## 8.4. Executive conclusion

Generate a short, data-driven conclusion answering:

1. Which ML model performs best independently?
2. Which ML model performs best for routing?
3. Does introducing ML improve the current LLM?
4. How many additional calls are correctly classified per 10,000?
5. What is the optimal validated threshold and coverage?
6. Which intents benefit most from ML intervention?
7. Which intents are negatively affected?
8. What improvement could be expected with a hypothetical 90% LLM?
9. Does the optimal ML configuration change between scenarios?
10. At what coverage does additional ML intervention become detrimental?
11. How does the value of ML change as LLM accuracy increases?
12. Which architecture should be recommended based on the available evidence?

Explain why hybrid performs better when supported by the results. Explicitly report when it does not.

Generate a final slide-ready summary containing the three most important findings in business language.

Do not hardcode conclusions or expected outcomes.

# 9. Important assumptions and limitations

Explicitly document that:

- The hypothetical 90% benchmark comes from 90 correct classifications among 100 manually reviewed transcripts.
- This estimate has sampling uncertainty and may reflect a different distribution of calls.
- Projected calculations assume constant expected LLM accuracy across ML confidence levels.
- Actual LLM accuracy on delegated calls may differ from overall performance.
- Projected results must be validated when a stronger LLM becomes available.
- Never present projections as measured performance of a specific future LLM.
- Identify whether reference labels are human-verified or model-generated.
- If reference labels are model-generated, evaluation measures agreement with those labels unless independently human-verified.

# 10. Expected deliverables

Update the four existing notebooks.

The expected execution order is:

1. ML experiments notebook:
   Run experiments, compare configurations, select winners and persist models.

2. ML-only notebook:
   Automatically load the winning standalone ML model and evaluate TEST.

3. LLM-only notebook:
   Evaluate the LLM on TEST and persist predictions.

4. Hybrid notebook:
   Automatically load the winning routing configurations, reuse LLM predictions, evaluate actual and projected performance and generate consolidated stakeholder results.

The experiments notebook must use cached LLM validation predictions when available.

Keep calculations and visualizations focused on model selection, final evaluation and stakeholder communication.

Avoid unnecessary features, duplicated outputs, repeated inference and excessive explanations.

Verify mathematical consistency across all tables and charts.

Ensure all downstream notebooks reproduce the selected configurations without manual changes.

Do not fabricate results when execution or required data is unavailable.

At completion, provide a concise summary of:

- Changes made to each notebook.
- Selected models and thresholds, if execution is possible.
- Generated artifacts and their locations.
- Notebook execution order.
- Remaining dependencies or limitations.