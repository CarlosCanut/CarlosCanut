# Restore Original Notebooks and Apply Minimal Evaluation Changes

IMPORTANT: This instruction supersedes my first message in this conversation.

The previous implementation introduced excessive changes to the existing notebooks. The original intention was to run the ML experiments, select the best-performing models and add evaluation metrics and visualizations to the existing working pipelines.

Do not redesign or reimplement the notebooks.

# 1. Restore the original state

Before making any new modifications, restore the affected notebooks to their exact state immediately BEFORE the first message of this conversation, which was the prompt titled:

"STT Classification — Experiments, Optimization and Final Evaluation"

- Create a backup of the current modified files before restoring anything.
- Use conversation checkpoints, original file versions, edit history, backups or verified Git history to recover the original implementation.
- Revert only changes introduced during this conversation.
- Preserve any pre-existing uncommitted changes and unrelated user modifications.
- Do not use a repository-wide reset or blindly restore files from Git HEAD.
- Do not reconstruct the original notebooks from memory.

Verify that the original notebooks have been successfully recovered before proceeding.

If the original state cannot be reliably recovered, STOP and explain what is missing before making further modifications.

# 2. Strict modification rules

Treat the restored notebooks as working implementations.

Preserve:

- Existing notebook structure and cell order.
- Existing imports and dependencies.
- Existing data loading and preprocessing.
- Existing feature engineering.
- Existing dataset splits.
- Existing masking mechanisms.
- Existing ML implementations and training logic.
- Existing LLM prompts, API calls and response parsing.
- Existing hybrid routing and inference logic.
- Existing variables, functions and naming conventions.
- Existing outputs and evaluation sections.

DO NOT:

- Rewrite entire notebooks.
- Replace existing pipelines.
- Refactor unrelated code.
- Delete existing cells.
- Introduce new dependencies.
- Introduce shared modules or helper files.
- Introduce model persistence or serialization mechanisms.
- Introduce automatic model loading between notebooks.
- Create new notebooks.
- Create interactive simulations, dashboards or widgets.
- Execute additional LLM requests.
- Modify existing code simply to improve its style.

Apply changes through small, targeted cell edits and append new evaluation cells at the end of the existing notebooks.

The only permitted modifications to existing implementation cells are the minimum changes required to:

1. Run the existing ML experiments.
2. Select the winning ML model and its existing configuration.
3. Update the ML model and routing threshold currently being used.
4. Expose existing predictions and scores when necessary for evaluation.

Reuse all existing functionality wherever possible.

# 3. ML experiments notebook

This is the only notebook where ML experimentation and model selection should happen.

Run the existing experiments using the existing implementation.

Do not redesign the experiment framework or introduce new modeling approaches.

Include the current standalone and hybrid ML configurations as baselines.

Append evaluation cells to answer the following questions.

## 3.1. Which ML model performs best independently?

Generate a ranked table containing:

- Experiment name.
- Model and configuration.
- Accuracy.
- Macro F1.
- Weighted F1.
- Correct predictions.
- Incorrect predictions.
- Errors per 10,000 calls.

Select the best model using VALIDATION accuracy as the primary metric and macro F1 as the tie-breaker.

Generate one Plotly grouped bar chart comparing accuracy, macro F1 and weighted F1.

## 3.2. Which ML model is best for routing?

Using the existing confidence or margin scores, evaluate cumulative acceptance thresholds.

Calculate:

- Coverage = accepted / total.
- Selective accuracy = correct accepted / accepted.
- Selective risk = incorrect accepted / accepted.
- Error capture rate = incorrect rejected / total incorrect ML predictions.

Generate a table comparing maximum achievable coverage at minimum selective accuracy targets of:

90%, 93%, 95%, 97% and 99%.

Generate one Plotly line chart comparing selective accuracy against coverage for all existing ML experiments.

## 3.3. Hybrid optimization using actual LLM results

Only perform this optimization if existing LLM validation predictions are available.

Reuse existing predictions without executing additional LLM requests.

For every existing ML experiment and confidence threshold, calculate:

- Coverage.
- Selective accuracy.
- Error capture rate.
- Corrections.
- Regressions.
- Net additional correct calls.
- LLM-only accuracy.
- Final hybrid accuracy.
- Improvement in percentage points.

Definitions:

Correction = accepted ML prediction correct and LLM prediction incorrect.

Regression = accepted ML prediction incorrect and LLM prediction correct.

Net additional correct calls = corrections - regressions.

Hybrid accuracy = total correct hybrid predictions / total calls.

Generate a ranked table showing the best operating point for each ML model.

Select the model and threshold maximizing actual hybrid validation accuracy.

If LLM validation predictions are unavailable, skip actual hybrid optimization and use the projected 90% winner as the predefined candidate for final evaluation.

## 3.4. Hybrid optimization using projected LLM accuracy

The business team previously evaluated 100 transcripts and considered 90 classifications correct.

Use this as a hypothetical 90% LLM accuracy benchmark.

Calculate for every ML experiment and threshold:

Projected hybrid accuracy =
    coverage × selective_accuracy
    + (1 - coverage) × projected_llm_accuracy

Projected improvement =
    coverage × (selective_accuracy - projected_llm_accuracy)

Additional correct calls per 10,000 =
    projected_improvement × 10000

Generate a ranked table containing:

- ML model.
- Threshold.
- Coverage.
- Selective accuracy.
- Error capture rate.
- Projected LLM accuracy.
- Projected hybrid accuracy.
- Projected improvement.
- Additional correct calls per 10,000.

Select the model and threshold maximizing projected hybrid accuracy.

Include 0% and 100% coverage as valid candidates.

Generate a Plotly chart showing:

- X-axis: ML coverage.
- Y-axis: projected hybrid accuracy.
- One curve per ML experiment.
- Horizontal 90% LLM accuracy baseline.
- Optimal operating point.
- Where increasing coverage starts reducing performance.
- Where hybrid performance falls below LLM-only performance, if applicable.

Generate the equivalent chart for actual hybrid performance if validation predictions are available.

## 3.5. Sensitivity analysis

Repeat the projected optimization using the existing ML predictions for hypothetical LLM accuracies of:

80%, 85%, 90%, 92.5%, 95% and 97.5%.

Generate one summary table:

| LLM accuracy | Best ML model | Threshold | Coverage | Selective accuracy | Hybrid accuracy | Improvement | Additional correct per 10K |
|---|---|---|---|---|---|---|---|

Generate one Plotly figure showing optimal ML coverage and maximum projected improvement as LLM accuracy increases.

Do not retrain models for this analysis.

## 3.6. Final model selection

Generate a final summary table:

| Objective | Selected model | Configuration | Threshold | Coverage | Selective accuracy | Validation accuracy |
|---|---|---|---|---|---|---|
| Standalone ML | | | | | | |
| Actual hybrid | | | | | | |
| Projected hybrid | | | | | | |

Clearly identify the exact model configuration and threshold that should be used in the existing downstream notebooks.

Do not introduce any new model persistence, loading or synchronization architecture.

# 4. ML-only notebook

Preserve the entire existing pipeline.

If the experiments identify a better standalone ML configuration, update ONLY the existing model selection and the minimum model-specific parameters required to reproduce the winning approach.

Keep the existing training and inference workflow.

If the current configuration remains the winner, leave the implementation unchanged.

Append new evaluation cells after the existing pipeline using its existing predictions.

Generate:

### Overall results table

- Accuracy.
- Macro F1.
- Weighted F1.
- Correct predictions.
- Incorrect predictions.
- Errors per 10,000 calls.

### Per-class results table

- Intent.
- Support.
- Predicted count.
- Precision.
- Recall.
- F1.

### Visualizations

- Filtered confusion matrix.
- Most frequent confusion pairs.

Reuse existing evaluation outputs when equivalent metrics already exist.

# 5. LLM-only notebook

DO NOT MODIFY THE EXISTING LLM IMPLEMENTATION.

Preserve all existing cells, API calls, prompts, masking, parsing and inference logic.

Only append evaluation cells using predictions already generated by the existing pipeline.

Generate the same overall results table, per-class table and visualizations as the ML-only notebook.

Additionally report failed requests, invalid classifications and missing predictions.

Do not execute new LLM requests.

# 6. Hybrid notebook

Preserve the entire existing hybrid implementation.

Only update the existing ML model selection, its required model-specific parameters and routing threshold according to the experiments.

Do not redesign the routing mechanism.

Do not modify the LLM implementation.

Append evaluation cells after the existing pipeline.

## 6.1. Actual hybrid results

Generate the same classification metrics as the standalone notebooks.

Additionally generate:

| Metric | Result |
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

Calculate comparison metrics using existing aligned predictions when available.

Generate a Plotly bar chart comparing corrections, regressions and net additional correct calls.

## 6.2. Projected hybrid results

Using the existing ML predictions and validation-selected configurations, generate the projected results for the different hypothetical LLM accuracy scenarios.

Highlight the 90% scenario.

Do not reoptimize thresholds on TEST.

Do not fabricate unavailable predictions or metrics.

# 7. Final stakeholder results

Append a final consolidated evaluation section to the hybrid notebook.

Use existing available results from each architecture without introducing new dependencies or changing existing inference pipelines.

## Actual performance

| Metric | Full ML | Full LLM | Hybrid |
|---|---|---|---|
| Accuracy | | | |
| Macro F1 | | | |
| Weighted F1 | | | |
| Correct calls | | | |
| Incorrect calls | | | |
| Errors per 10K | | | |
| ML coverage | | | |
| Selective accuracy | | | |
| Error capture rate | | | |
| Improvement vs LLM | | | |
| Additional correct calls per 10K | | | |

## Projected performance

| Metric | Full ML | Hypothetical LLM | Projected hybrid |
|---|---|---|---|
| Accuracy | | 90% | |
| Correct calls per 10K | | | |
| Errors per 10K | | | |
| ML coverage | | | |
| Selective accuracy | | | |
| Improvement vs LLM | | | |
| Additional correct calls per 10K | | | |

Generate presentation-ready Plotly charts comparing:

1. Actual accuracy, macro F1 and weighted F1 across architectures.
2. Errors per 10,000 calls.
3. Projected hybrid accuracy vs LLM-only accuracy across hypothetical scenarios.

Generate a short business conclusion explaining the best-performing architecture, additional correct classifications and potential improvements with stronger LLMs.

Base conclusions exclusively on available results.

# 8. Documentation and experimental integrity

Add one short Markdown introduction to each notebook without replacing existing documentation.

Explain:

- What question the notebook answers.
- Which approach is used.
- Which metrics are evaluated.
- How to interpret the results.

Keep explanations concise and business-friendly.

Preserve TRAIN, VALIDATION and TEST separation.

Never select models or thresholds using TEST results.

Clearly distinguish measured results from projections.

Document that projected calculations assume constant expected LLM accuracy across ML confidence levels and that the 90% benchmark comes from a limited sample of 100 transcripts.

# 9. Implementation and verification

Complete the work in this order:

1. Restore and verify the original notebook versions.
2. Inspect the original implementations and identify the minimum required changes.
3. Append the experiment evaluation cells.
4. Run the existing ML experiments.
5. Identify the winning models and thresholds.
6. Update only the necessary model-specific cells in the ML-only and hybrid notebooks.
7. Append evaluation cells to the existing pipelines.
8. Verify all changes against the restored original versions.

If the experiments cannot be executed, do not guess winning configurations or replace existing models without evidence.

If any requested metric cannot be calculated using existing predictions, explain the missing dependency instead of redesigning the pipeline.

Before finishing, verify that:

- No original cells were unnecessarily deleted or rewritten.
- Existing preprocessing and dataset splits remain unchanged.
- Existing LLM inference logic remains unchanged.
- No unnecessary dependencies or files were introduced.
- Original notebook functionality is preserved.
- New evaluation cells reference the existing variables correctly.

Provide a concise summary for each notebook containing:

- Original cells modified and why.
- New cells appended.
- Experiments executed.
- Selected models and thresholds.
- Any remaining limitations.

The priority is preserving the existing working notebooks.

This is an incremental evaluation and model-selection task, not a notebook refactoring or architecture redesign task.