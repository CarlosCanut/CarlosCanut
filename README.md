# STT Classification — Incremental Experiment Optimization and Evaluation

## Reference notebooks

- ML experiments notebook: [INSERT FILE]
- ML-only classification notebook: [INSERT FILE]
- LLM-only classification notebook: [INSERT FILE]
- Hybrid ML + LLM notebook: [INSERT FILE]

# 1. Objective

The existing notebooks are already implemented. I want to extend their evaluation capabilities, run new ML experiments and update the selected ML models based on the experimental results.

We have three classification architectures:

1. Fully local ML classification.
2. Full LLM classification.
3. Hybrid ML + LLM classification.

The new objectives are:

- Identify the best fully local ML model.
- Identify the best ML model and confidence threshold for hybrid classification.
- Evaluate how much introducing ML improves the current LLM.
- Estimate the potential improvement when using a stronger LLM.
- Generate understandable metrics, tables and visualizations suitable for technical analysis and stakeholder presentations.

Cost is currently not a constraint. Prioritize classification quality and reliability.

# 2. IMPORTANT — Modification boundaries

Preserve the existing notebook implementations.

Prefer adding new Markdown and code cells. Modify existing cells only when strictly required to implement the requested changes.

Permitted modifications include:

- Removing embedding-based approaches and Ruri.
- Adding or adjusting ML experiment configurations.
- Retaining predictions and confidence scores required for evaluation.
- Updating the selected ML model based on experiment results.
- Updating model loading and model-specific parameters when required.
- Updating the hybrid confidence threshold.
- Updating Markdown cells that describe the selected models, methodology or evaluation.
- Replacing obsolete or duplicated evaluation calculations when necessary.

Do not:

- Rewrite entire notebooks.
- Restructure existing pipelines.
- Refactor unrelated code.
- Change the existing data loading, cleaning or filtering.
- Change TRAIN, VALIDATION or TEST splits.
- Change PII masking.
- Change LLM skills, prompts or API integration.
- Change the existing LangGraph architecture.
- Introduce new architectural patterns or unnecessary dependencies.
- Introduce new model persistence mechanisms.
- Rename existing variables unnecessarily.
- Create interactive simulations, dashboards or widgets.
- Duplicate existing functionality.
- Execute unnecessary LLM requests.

Reuse the existing implementation, variables, functions, prediction outputs and model-loading mechanisms.

Keep all changes minimal, readable and consistent with the current notebook style.

# 3. Remove embedding-based approaches

Remove all embedding-based ML experiments and implementations from the four notebooks, including Ruri.

Remove their associated:

- Model configurations.
- Imports and dependencies used exclusively by those approaches.
- Model downloading and initialization.
- Embedding generation.
- Embedding-specific preprocessing.
- Training and inference branches.
- Hybrid combinations involving embeddings.
- Experimental comparisons.
- Obsolete Markdown references.

Preserve shared functionality required by the remaining approaches.

Do not introduce any new embedding models, pretrained transformer models or external model downloads.

The local ML experiments must focus on traditional machine learning and sparse text representations that can run locally on CPU.

# 4. Notebook documentation

Update or add a short Markdown introduction to each notebook explaining:

- What business question we are answering.
- Which methodology we are using.
- Why this methodology is appropriate.
- Which metrics we evaluate.
- How to interpret the results.

Before each new evaluation section, add a concise Markdown cell explaining:

- What we are calculating.
- Why it matters.
- The mathematical formula when relevant.
- What the result means in business terms.

Keep explanations concise and easy to understand.

# 5. Experimental methodology

Preserve the current data preparation and experimental methodology.

- TRAIN: model training and permitted calibration.
- VALIDATION: model comparison and threshold optimization.
- TEST: final independent evaluation.

Never select models or optimize thresholds using TEST results.

Use consistent labels, unique call identifiers and evaluation populations across approaches.

The best standalone ML model and the best hybrid ML model can be different configurations.

Evaluate two hybrid scenarios:

### Scenario A — Actual LLM performance

Use the existing GPT-5-mini predictions to measure the real contribution of introducing ML.

### Scenario B — Projected LLM performance

The business team previously evaluated 100 manually reviewed transcripts and considered 90 classifications correct.

Use 90% as a hypothetical LLM accuracy benchmark to estimate the potential contribution of ML when a stronger LLM becomes available.

Clearly differentiate measured results from projections.

# 6. ML experiments notebook

This notebook is responsible for all ML experimentation, comparison and model selection.

Reuse the existing experiment framework and extend it only where necessary.

## 6.1. ML experiments

Preserve and run the existing non-embedding experiments.

Include the current standalone and hybrid ML configurations as baselines, provided they do not use embeddings.

Evaluate relevant lightweight variations of:

- TF-IDF + Logistic Regression.
- TF-IDF + Linear SVM.
- TF-IDF + calibrated Linear SVM.
- Existing character n-gram configurations.
- Existing word n-gram configurations, where appropriate for the Japanese preprocessing.
- Combined sparse feature representations where supported.
- Relevant regularization and class-weight configurations.

Reuse existing feature engineering and preprocessing.

Avoid unnecessarily large hyperparameter searches and expensive experiments.

Prioritize meaningful comparisons that could improve either standalone classification or selective classification.

Store the validation predictions and confidence scores in memory so that threshold evaluations do not require retraining.

## 6.2. Objective A — Best fully local ML model

Evaluate every experiment using:

- Overall accuracy.
- Macro F1.
- Weighted F1.
- Correct predictions.
- Incorrect predictions.
- Errors per 10,000 calls.

Generate a ranked comparison table:

| Experiment | Model | Features | Parameters | Accuracy | Macro F1 | Weighted F1 | Errors per 10K |
|---|---|---|---|---|---|---|---|

Model selection priority:

1. Highest validation accuracy.
2. Highest macro F1 as tie-breaker.
3. Per-class precision and recall to identify important weaknesses.
4. Weighted F1 as a supporting metric.

Generate a Plotly grouped bar chart comparing accuracy, macro F1 and weighted F1 across experiments.

Clearly identify the best fully local ML configuration and its improvement over the current baseline.

## 6.3. Objective B — Best ML model for hybrid routing

Evaluate how well each ML model distinguishes reliable predictions from unreliable predictions.

Use the existing confidence or margin mechanism.

Evaluate cumulative acceptance thresholds across the complete achievable coverage range.

Accept all predictions meeting or exceeding the corresponding threshold.

Include 0% and 100% coverage.

Calculate:

Coverage =
    accepted calls / total calls

Selective accuracy =
    correct accepted calls / accepted calls

Selective risk =
    incorrect accepted calls / accepted calls

Error capture rate =
    incorrect rejected calls / total incorrect ML predictions

Additionally calculate:

- Accepted calls.
- Rejected calls.
- Correct accepted predictions.
- Incorrect accepted predictions.
- Correct rejected predictions.
- Incorrect rejected predictions.

Generate the following comparison tables.

### Table A — Maximum coverage at fixed selective accuracy

| Experiment | Coverage @ 90% | Coverage @ 93% | Coverage @ 95% | Coverage @ 97% | Coverage @ 99% |
|---|---|---|---|---|---|

### Table B — Reliability at equivalent coverage

Compare selective accuracy and error capture rate at coverage targets of:

- 5%
- 10%
- 20%
- 30%
- 40%
- 50%
- 60%
- 80%
- 100%

Report actual achievable coverage when confidence-score ties prevent exact targets.

Generate a Plotly line chart:

- X-axis: ML coverage.
- Y-axis: selective accuracy.
- One curve per ML experiment.

Compare models at equivalent operating points because raw confidence scores may differ between models.

Do not independently maximize selective accuracy or error capture rate, as rejecting nearly everything can artificially improve both metrics.

## 6.4. Actual hybrid optimization

Perform this optimization only if existing LLM validation predictions are available.

Align ML and LLM predictions using the existing unique call identifiers.

For every ML configuration and confidence threshold, calculate:

- Coverage.
- Selective accuracy.
- Error capture rate.
- LLM-only accuracy.
- LLM accuracy on accepted calls.
- LLM accuracy on rejected calls.
- Corrections.
- Regressions.
- Net additional correct calls.
- Final hybrid accuracy.
- Improvement in percentage points.
- Additional correct calls per 10,000.

Definitions:

Correction =
    Accepted ML prediction is correct while the LLM prediction is incorrect.

Regression =
    Accepted ML prediction is incorrect while the LLM prediction is correct.

Net additional correct calls =
    corrections - regressions

Hybrid accuracy =
    (correct accepted ML predictions +
    correct delegated LLM predictions)
    / total calls

Accuracy improvement =
    hybrid accuracy - LLM-only accuracy

Additional correct calls per 10,000 =
    accuracy improvement × 10000

Generate a ranked comparison table containing the best operating point for each experiment.

| Model | Threshold | Coverage | Selective accuracy | ECR | Corrections | Regressions | Net correct | Hybrid accuracy | Improvement |
|---|---|---|---|---|---|---|---|---|---|

Select the model and threshold maximizing actual hybrid validation accuracy.

Use macro F1 as the secondary selection criterion.

If LLM validation predictions are unavailable:

- Skip actual hybrid optimization.
- Do not execute additional LLM requests.
- Use the projected 90% winner as the predefined routing candidate for actual hybrid TEST evaluation.
- Clearly explain this limitation.

## 6.5. Projected hybrid optimization

Define a configurable parameter:

PROJECTED_LLM_ACCURACY = 0.90

Use actual ML validation predictions and selective accuracy.

Assume the hypothetical LLM maintains the same expected accuracy across ML confidence levels.

For every ML experiment and achievable threshold, calculate:

Projected hybrid accuracy =
    coverage × selective_accuracy
    + (1 - coverage) × projected_llm_accuracy

Projected improvement =
    coverage × (selective_accuracy - projected_llm_accuracy)

Projected additional correct calls =
    projected_improvement × total_calls

Projected additional correct calls per 10,000 =
    projected_improvement × 10000

Generate a ranked table containing the optimal operating point for each experiment.

| Model | Threshold | Coverage | Selective accuracy | ECR | Projected hybrid accuracy | Improvement | Additional correct per 10K |
|---|---|---|---|---|---|---|---|

Select the configuration maximizing projected hybrid validation accuracy.

Include 0% ML coverage as a valid candidate.

Do not generate artificial LLM predictions or fabricate projected classification metrics that cannot be derived from aggregate accuracy.

## 6.6. Hybrid optimization visualizations

Generate the following Plotly charts.

### Chart A — Actual hybrid accuracy vs ML coverage

Generate when actual LLM validation predictions are available.

### Chart B — Projected hybrid accuracy vs ML coverage

Generate using the hypothetical 90% LLM accuracy.

For both charts:

- X-axis: ML coverage from 0% to 100%.
- Y-axis: final hybrid accuracy.
- One curve per ML experiment.
- Horizontal LLM-only accuracy baseline.
- Highlight the optimal operating point.
- Highlight the maximum improvement.
- Identify where increasing ML coverage reduces performance.
- Identify where hybrid accuracy falls below LLM-only accuracy, if applicable.

Include hover information with model, threshold, coverage, selective accuracy and improvement.

Distinguish between the optimal operating point and the point where introducing ML becomes worse than using the LLM alone.

Verify that:

- 0% ML coverage reproduces LLM-only accuracy.
- 100% ML coverage reproduces ML-only accuracy.

## 6.7. Sensitivity analysis

Repeat the projected optimization using the existing ML validation predictions for:

PROJECTED_LLM_ACCURACIES = [
    0.80,
    0.85,
    0.90,
    0.925,
    0.95,
    0.975
]

Independently identify the optimal ML model and threshold for each hypothetical LLM accuracy.

Generate:

| LLM accuracy | Best ML model | Threshold | Coverage | Selective accuracy | Hybrid accuracy | Improvement | Additional correct per 10K |
|---|---|---|---|---|---|---|---|

Generate one Plotly figure with two subplots:

- Optimal ML coverage vs assumed LLM accuracy.
- Maximum projected improvement vs assumed LLM accuracy.

Explain how the potential contribution of ML changes as stronger LLMs become available.

Do not retrain models for this analysis.

## 6.8. Final experiment selection

Generate a final summary table:

| Objective | Selected model | Configuration | Threshold | Coverage | Selective accuracy | Final validation accuracy |
|---|---|---|---|---|---|---|
| Best standalone ML | | | | | | |
| Best actual hybrid | | | | | | |
| Best projected hybrid | | | | | | |

Clearly identify the winning ML configuration, hyperparameters, feature representation, confidence mechanism and threshold.

Use these results to update the existing ML-only and hybrid implementations where required.

Reuse the current model training, saving and loading mechanisms.

Do not introduce a new model management architecture.

# 7. ML-only notebook

Preserve the existing implementation.

Review the results from the experiments notebook.

If a different standalone ML configuration performs better:

- Update the selected ML model.
- Update the required model-specific parameters.
- Update the feature configuration when required.
- Update model training or loading references when required.
- Update the corresponding Markdown explanations.
- Reproduce the exact winning experiment configuration.

If the current configuration remains the winner, preserve it.

Do not repeat experimentation or threshold optimization.

Evaluate the selected standalone ML model on the complete eligible TEST dataset.

Append the following evaluation sections.

## 7.1. Overall results

| Model | Total calls | Correct | Incorrect | Accuracy | Macro F1 | Weighted F1 | Errors per 10K |
|---|---|---|---|---|---|---|---|

## 7.2. Per-class results

| Intent | Support | Predicted count | Precision | Recall | F1 | False positives | False negatives |
|---|---|---|---|---|---|---|---|

## 7.3. Visualizations

Generate:

- Filtered confusion matrix focusing on the most important errors.
- Horizontal bar chart showing the most frequent confusion pairs.
- Per-class precision and recall comparison for the most relevant intents.

Reuse existing equivalent evaluations and visualizations where available.

# 8. LLM-only notebook

Preserve the existing LLM implementation completely.

Do not modify:

- Model configuration.
- English or Japanese skills.
- Prompts.
- API integration.
- PII masking.
- LangGraph workflow.
- Response processing.

Only append the new evaluation and explanatory cells.

Use the existing LLM predictions on TEST.

Generate the same:

- Overall results table.
- Per-class results table.
- Confusion matrix.
- Most frequent confusion pairs chart.
- Per-class precision and recall comparison.

Additionally report:

- Failed requests.
- Invalid classifications.
- Missing predictions.
- Successful classification rate.

Do not silently exclude unsuccessful predictions from overall evaluation.

Reuse these predictions for hybrid evaluation wherever available.

# 9. Hybrid notebook

Preserve the existing hybrid architecture.

Update only the ML component and the corresponding routing configuration based on the experiments.

Where required:

- Change the selected ML model.
- Update model-specific parameters.
- Update the feature representation.
- Update the existing model loading reference.
- Update the confidence calculation when required by the winning model.
- Update the selected confidence threshold.
- Update Markdown descriptions.

Do not modify the LLM component or redesign the routing workflow.

Use the validated actual hybrid winner when available. Otherwise, use the projected 90% winner.

Ensure any previously generated predictions correspond to the newly selected ML configuration before evaluating them.

## 9.1. Actual hybrid evaluation

Generate the same overall classification and per-class evaluation tables as the standalone notebooks.

Additionally generate:

| Metric | Result |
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

Calculate comparative metrics using aligned predictions from the same transcripts.

Generate:

- Filtered confusion matrix.
- Plotly bar chart comparing corrections, regressions and net additional correct calls.
- Table showing which intents benefit most from ML intervention and which experience regressions.

Verify that the net improvement calculated from corrections and regressions matches the difference between hybrid and LLM-only accuracy.

## 9.2. Projected hybrid evaluation

Evaluate the configurations selected during validation for each hypothetical LLM accuracy scenario using their corresponding TEST ML predictions.

Generate:

| Assumed LLM accuracy | Model | Threshold | Coverage | Selective accuracy | Projected hybrid accuracy | Improvement | Additional correct per 10K |
|---|---|---|---|---|---|---|---|

Highlight the 90% business benchmark.

Do not reoptimize thresholds using TEST.

Do not fabricate projected precision, recall, F1, corrections or regressions.

# 10. Consolidated stakeholder results

Append a final evaluation section to the hybrid notebook using available results from the three architectures.

This section should provide the information required for a final management presentation.

## 10.1. Actual measured performance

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
| Improvement vs LLM | | | |
| Additional correct calls per 10K | | | |

## 10.2. Projected future performance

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

## 10.3. Presentation-ready visualizations

Generate three concise Plotly charts:

1. Grouped bar chart comparing actual accuracy, macro F1 and weighted F1 across architectures.

2. Bar chart comparing errors per 10,000 calls across architectures, clearly separating measured and projected results.

3. Line chart showing LLM-only accuracy vs projected hybrid accuracy across the hypothetical LLM performance scenarios.

Use consistent colors, readable labels, direct values and descriptive titles.

Keep the visualizations suitable for inclusion in PowerPoint slides.

## 10.4. Executive conclusion

Generate a concise, data-driven conclusion answering:

- Which ML model performs best independently?
- Which ML model performs best for hybrid routing?
- Does introducing ML improve the current LLM?
- How many additional calls are correctly classified per 10,000?
- What is the optimal validated threshold and coverage?
- Which intents benefit most from ML?
- What improvement could be expected with a hypothetical 90% LLM?
- How does the optimal ML configuration change as LLM performance improves?
- At what coverage does additional ML intervention become detrimental?
- Which architecture should be recommended based on the available evidence?

Generate three short, slide-ready business findings.

Do not hardcode conclusions or assume that hybrid must outperform the other approaches.

# 11. Assumptions and limitations

Clearly document that:

- The 90% business benchmark comes from 90 correct classifications among 100 manually reviewed transcripts.
- This estimate has sampling uncertainty.
- Projected calculations assume constant expected LLM accuracy across ML confidence levels.
- Actual LLM performance on delegated calls may differ.
- Projected results require validation when a stronger LLM becomes available.
- Projections are not measured results of a specific future LLM.
- If reference labels are model-generated, evaluation represents agreement with those labels unless independently human-verified.

# 12. Implementation order and final verification

Complete the work in the following order:

1. Inspect the existing notebooks and identify the minimum required modifications.
2. Remove embedding-based approaches and Ruri.
3. Extend the existing ML experiments and evaluation cells.
4. Run the ML experiments where execution is available.
5. Identify the winning configurations.
6. Update the selected models and thresholds in the existing downstream notebooks.
7. Append evaluation cells and visualizations.
8. Verify mathematical consistency and notebook functionality.

If experiments cannot be executed, do not invent winning models or replace the current non-embedding configurations without evidence.

If the current model being removed uses embeddings, retain an existing supported non-embedding baseline and clearly identify it as provisional.

If a metric requires unavailable predictions, report the missing dependency instead of restructuring the existing pipeline.

Before finishing, verify that:

- All embedding and Ruri approaches have been removed.
- No unrelated implementation cells were modified.
- Existing dataset splits remain unchanged.
- Existing LLM inference functionality remains unchanged.
- No unnecessary architecture or dependencies were introduced.
- New evaluation cells reference existing variables correctly.
- Updated models reproduce their selected experiment configurations.
- No TEST results were used for model selection.
- No results were fabricated.

Provide a concise summary for each notebook containing:

- Existing cells modified and why.
- New cells added.
- Embedding-related functionality removed.
- Experiments executed.
- Winning models and thresholds.
- Remaining limitations or dependencies.

The highest priority is preserving the existing working pipelines while extending their experimentation and evaluation capabilities.

Make targeted changes only where required.