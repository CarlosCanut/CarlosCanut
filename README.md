# STT Classification — Experiments, Optimization and Final Evaluation

## Reference files

- ML experiments notebook: [INSERT FILE]
- ML-only notebook: [INSERT FILE]
- LLM-only notebook: [INSERT FILE]
- Hybrid ML + LLM notebook: [INSERT FILE]

## 1. Objective

Update the existing notebooks to evaluate and compare three classification architectures:

- Standalone ML.
- Standalone LLM.
- Hybrid ML + LLM.

Evaluate hybrid performance under two scenarios:

- Actual performance using existing GPT-5-mini predictions.
- Projected performance assuming 90% LLM accuracy, based on the business team's previous evaluation of 100 transcripts.

Cost is currently not a constraint. Optimize classification quality and quantify the additional value of introducing ML.

Keep the implementation minimal, efficient and focused on experiment selection and presentation-ready results.

Do not create dashboards, interactive simulations, widgets or unnecessary calculations.

## 2. General requirements

- Preserve existing preprocessing, data splits, masking, models and inference logic.
- Reuse existing predictions and functionality.
- Run ML experiments exclusively in the experiments notebook.
- Avoid repeated training, inference and LLM requests.
- Use VALIDATION for model selection and threshold optimization.
- Use TEST exclusively for final independent evaluation.
- Ensure all approaches evaluate the same transcripts.
- Use Plotly for clean, presentation-ready charts.
- Format results consistently using percentages, percentage points and normalized counts per 10,000 calls.

Add a concise Markdown header to each notebook explaining:

- What question we are answering.
- How we are answering it.
- Which metrics we use and why.
- How results should be interpreted.

Before each evaluation section, briefly explain the metrics in business terms and include relevant formulas.

## 3. ML experiments notebook

Run all existing ML experiments and independently identify:

1. Best standalone ML model.
2. Best hybrid ML model using actual LLM performance.
3. Best hybrid ML model assuming 90% LLM performance.

Do not assume the same configuration wins all three objectives.

### 3.1. Standalone ML comparison

Generate a ranked table containing:

| Experiment | Model | Features | Accuracy | Macro F1 | Weighted F1 | Correct | Incorrect | Errors per 10K |
|---|---|---|---|---|---|---|---|---|

Select the best model using:

1. Highest accuracy.
2. Highest macro F1 as tie-breaker.
3. Per-class performance to identify critical weaknesses.

Generate one Plotly grouped bar chart comparing accuracy, macro F1 and weighted F1 across experiments.

### 3.2. ML routing comparison

For every ML experiment, sweep the existing confidence or margin thresholds using efficient cumulative calculations.

Calculate:

- Coverage = accepted / total.
- Selective accuracy = correct accepted / accepted.
- Selective risk = incorrect accepted / accepted.
- Error capture rate = incorrect rejected / total ML errors.

Generate a comparison table showing maximum achievable coverage at minimum selective accuracy targets of:

90%, 93%, 95%, 97% and 99%.

Generate a Plotly chart comparing selective accuracy against coverage for each ML experiment.

### 3.3. Actual hybrid optimization

Using existing aligned ML and LLM validation predictions, evaluate every ML configuration and achievable threshold.

Accept ML predictions above the threshold and use LLM predictions otherwise.

Calculate:

- Corrections: accepted ML correct and LLM incorrect.
- Regressions: accepted ML incorrect and LLM correct.
- Net additional correct calls = corrections - regressions.
- Hybrid accuracy = total correct hybrid predictions / total calls.
- Improvement = hybrid accuracy - LLM-only accuracy.

Generate one ranked table containing the best operating point for each experiment.

| Model | Threshold | Coverage | Selective accuracy | ECR | Corrections | Regressions | Net correct | LLM accuracy | Hybrid accuracy | Improvement |
|---|---|---|---|---|---|---|---|---|---|---|

Select the configuration maximizing actual hybrid accuracy, using macro F1 as tie-breaker.

If LLM validation predictions are unavailable, use the projected winner as a predefined routing candidate for actual TEST evaluation.

Do not optimize on TEST or execute additional LLM requests without authorization.

Explicitly report when actual hybrid optimization is unavailable.

### 3.4. Projected hybrid optimization

Define:

PROJECTED_LLM_ACCURACY = 0.90

Use actual ML predictions and selective accuracy.

Calculate:

Projected hybrid accuracy =
    coverage × selective_accuracy
    + (1 - coverage) × projected_llm_accuracy

Projected improvement =
    coverage × (selective_accuracy - projected_llm_accuracy)

Projected additional correct calls per 10K =
    projected_improvement × 10000

Generate one ranked table containing the optimal operating point for each ML experiment.

| Model | Threshold | Coverage | Selective accuracy | ECR | Projected LLM accuracy | Projected hybrid accuracy | Improvement | Additional correct per 10K |
|---|---|---|---|---|---|---|---|---|

Select the configuration maximizing projected hybrid accuracy.

Include 0% and 100% coverage in both optimization scenarios.

### 3.5. Optimization charts

Generate two Plotly line charts:

1. Actual hybrid accuracy vs ML coverage, when validation predictions are available.
2. Projected hybrid accuracy vs ML coverage.

For each chart:

- X-axis: ML coverage.
- Y-axis: hybrid accuracy.
- One curve per ML experiment.
- Horizontal LLM-only accuracy baseline.
- Highlight the optimal operating point.
- Highlight where additional ML coverage reduces performance.
- Identify where hybrid performance falls below LLM-only performance, if applicable.

### 3.6. Sensitivity analysis

Repeat projected optimization for LLM accuracy assumptions of:

80%, 85%, 90%, 92.5%, 95% and 97.5%.

Generate one summary table:

| LLM accuracy | Best ML model | Threshold | Coverage | Selective accuracy | Hybrid accuracy | Improvement | Additional correct per 10K |
|---|---|---|---|---|---|---|---|

Generate one Plotly figure with two subplots:

- Optimal ML coverage vs assumed LLM accuracy.
- Maximum projected improvement vs assumed LLM accuracy.

### 3.7. Final experiment selection

Generate a final summary table:

| Objective | Selected model | Configuration | Threshold | Coverage | Selective accuracy | Final validation accuracy |
|---|---|---|---|---|---|---|
| Standalone ML | | | | | | |
| Actual hybrid | | | | | | |
| Projected hybrid | | | | | | |

Save the selected configurations, trained models and thresholds for reuse in the final evaluation notebooks.

## 4. ML-only notebook

Load the selected standalone ML model and evaluate all TEST transcripts without rerunning experiments.

Generate:

### Overall results

| Model | Total calls | Correct | Incorrect | Accuracy | Macro F1 | Weighted F1 | Errors per 10K |
|---|---|---|---|---|---|---|---|

### Per-class results

| Intent | Support | Predicted count | Precision | Recall | F1 |
|---|---|---|---|---|---|

### Visualizations

- Filtered confusion matrix focusing on important errors.
- Horizontal bar chart showing the most frequent confusion pairs.

Save predictions and final metrics for consolidated comparison.

## 5. LLM-only notebook

Evaluate all TEST transcripts using the existing LLM implementation.

Generate exactly the same overall results table, per-class table and visualizations as the ML-only notebook.

Additionally report failed requests, invalid predictions and missing classifications.

Do not silently exclude unsuccessful predictions from evaluation.

Save predictions and final metrics for reuse in the hybrid notebook.

## 6. Hybrid notebook

Load the frozen ML configurations and existing LLM predictions.

Evaluate the actual and projected hybrid approaches on TEST without repeating model selection or threshold optimization.

### 6.1. Actual hybrid results

Generate the same overall classification and per-class tables as the standalone notebooks.

Additionally generate:

| Routing metric | Result |
|---|---|
| Selected ML model | |
| Confidence threshold | |
| ML coverage | |
| LLM coverage | |
| Selective accuracy | |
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
- Table showing which intents benefit most from ML and which experience regressions.

### 6.2. Projected hybrid results

Evaluate the frozen configurations selected for each hypothetical LLM accuracy scenario.

Generate:

| Assumed LLM accuracy | Model | Coverage | Selective accuracy | Projected hybrid accuracy | Improvement | Additional correct per 10K |
|---|---|---|---|---|---|---|

Highlight the 90% benchmark.

Do not fabricate projected F1, precision, recall, corrections or regressions.

## 7. Final consolidated results for stakeholders

At the end of the hybrid notebook, consolidate the results from all three evaluation notebooks.

Create presentation-ready tables and charts suitable for a final management slide.

### Table A — Actual performance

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
| Accuracy improvement vs LLM | | | |
| Additional correct calls per 10K | | | |

### Table B — Projected performance

| Metric | Full ML | Hypothetical LLM | Projected hybrid |
|---|---|---|---|
| Accuracy | | 90% | |
| Correct calls per 10K | | | |
| Errors per 10K | | | |
| ML coverage | | | |
| Selective accuracy | | | |
| Improvement vs LLM | | | |
| Additional correct calls per 10K | | | |

### Final presentation charts

Generate three concise Plotly charts:

1. Grouped bar chart comparing actual accuracy, macro F1 and weighted F1 across all three architectures.
2. Bar chart comparing actual and projected errors per 10,000 calls for the corresponding architectures.
3. Line chart showing LLM-only vs projected hybrid accuracy across all hypothetical LLM performance scenarios.

Use consistent colors, clear legends, direct value labels and descriptive titles.

### Executive conclusion

Generate a short, data-driven conclusion covering:

- Best standalone ML model.
- Best hybrid configuration.
- Actual improvement over LLM-only.
- Projected improvement over the 90% benchmark.
- Additional correctly classified calls per 10,000.
- How hybrid value changes as LLM performance improves.
- Recommended architecture and supporting evidence.

Explain why hybrid performs better when supported by the results. Explicitly report when it does not.

Produce a final slide-ready summary containing the three most important findings in business language.

## 8. Important assumptions

- The hypothetical 90% benchmark comes from 90 correct classifications among 100 manually reviewed transcripts.
- This estimate has sampling uncertainty.
- Projected calculations assume constant expected LLM accuracy across ML confidence levels.
- Actual performance on delegated calls may differ.
- Clearly separate measured results from projections.
- Never present projections as measured performance of a future LLM.
- Identify whether reference labels are human-verified or model-generated.

## 9. Expected deliverables

Update the four existing notebooks.

Keep calculations and visualizations focused on model selection, final evaluation and stakeholder communication.

Avoid unnecessary features, duplicated outputs and excessive explanations.

At completion, summarize the changes made to each notebook and their execution order.