Extend the existing notebook with a new section called "Prediction Reliability and Fallback Analysis", immediately before the TEST evaluation.

The objective is to understand how reliably the model distinguishes correct from incorrect predictions and how much workload we could automate while maintaining high accuracy, using an LLM as a potential fallback.

Use only VALIDATION data and the existing trained best_model. Do not modify previous cells, retrain models or implement the actual LLM fallback.

Generate the following analyses:

### 1. Prediction reliability
- Calculate Top-1 score, Top-2 score and prediction margin (Top-1 minus Top-2).
- Overlapping histograms comparing correct vs incorrect predictions for both maximum score and margin.
- Summary table with mean, median and percentiles for both populations.
- Table showing observed accuracy and sample count per score and margin interval.

### 2. Top-K accuracy
- Table and bar chart for Top-1, Top-2, Top-3 and Top-5 accuracy.
- Include additional correct candidates and percentage of original errors covered.

### 3. Accuracy vs coverage
Evaluate maximum score and prediction margin thresholds independently.
- Plot accuracy vs coverage curves for both methods.
- Generate threshold tables containing:
  - Threshold
  - Accepted predictions
  - Coverage %
  - Accepted prediction accuracy %
  - Incorrectly accepted predictions
  - LLM fallback %
  - Percentage of original errors captured
  - Correct predictions unnecessarily deferred

- Summary table showing maximum coverage achievable at 85%, 90%, 95% and 98% accuracy, including sample counts.

### 4. Per-category reliability
Using an adjustable acceptance threshold:
- Per-ID table showing accepted predictions, rejected predictions, accepted TP, FP, precision and coverage.
- Heatmap highlighting categories with poor reliability.
- Most frequent confusion pairs before and after applying the threshold.
- Percentage of errors where the correct ID was the second-highest prediction.

### 5. Fallback effectiveness
- A 2x2 confusion matrix comparing correct/incorrect predictions against accepted/rejected predictions.

Keep the implementation minimal, readable and CPU-efficient, using existing libraries and variables. Calculate prediction scores once and reuse them.

Before each analysis, include a short Markdown cell explaining what it measures, why it matters and how to interpret the results. Use descriptive column names, readable charts and clear percentages.

Treat prediction scores as uncalibrated. Include sample sizes and flag results with insufficient observations. Do not invent results or assume that an LLM will correct every rejected prediction.
