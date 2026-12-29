## References

- ID1_Evidence.xlsx — S7_Rank
- [Hybrid ML experiment rankings]
- [Selected routing configuration]
- [MetLife reference slide: ML solution achieves 62.92% accuracy]
- [Corporate PowerPoint template, if available]

## Task

Create one editable PowerPoint slide presenting the selection of the ML model used within the hybrid classification architecture.

## Content

Section label:
STT INTENT CLASSIFICATION | HYBRID MODEL SELECTION

Title:
Selecting the best model for hybrid classification

Subtitle:
Confidence-based routing | Projected performance assuming 90% LLM accuracy

## Visual style

- White background, 16:9.
- Arial throughout.
- Dark navy title, 28–30 pt bold.
- Uppercase dark teal section label, 11 pt bold.
- Gray subtitle, 14 pt.
- Approximately 5% horizontal margins.
- Match the ranked comparison table from slide 4.
- Preserve generous whitespace above and below the table.

## Main table

Create a large editable comparison table.

Columns:

| Method | ML coverage | Selective accuracy | Error capture rate | Projected hybrid accuracy |

Show the top three existing routing configurations evaluated under the same 90% LLM assumption.

Use gold, silver and bronze circular rank indicators.

Table styling:

- Dark slate #263D46 header.
- White bold header labels.
- Alternating white and light gray rows.
- Bold selected model.
- Consistent percentage formatting.
- Left-aligned method names.
- Center-aligned numeric columns.

The previously selected routing configuration was Logistic Regression using combined character and word features with keywords.

Verify the reported configuration, approximately 15% coverage and 84.9% selective accuracy.

Preserve the original model selection ranking.

Do not compare ranking candidates using different LLM assumptions.

If comparable final results are only available for the selected configuration, show the ranked shortlist and a separate selected-model performance panel.

## Supporting explanation

Below the table, include three short definitions:

Coverage — Percentage of calls handled by ML.

Selective accuracy — Percentage of accepted predictions that are correct.

Error capture rate — Percentage of potential ML mistakes delegated to the LLM.

## Bottom takeaway

Use a wide rectangular callout with subtle gray borders.

Text:
The model selected for hybrid routing can differ from the best standalone classifier because it is evaluated on the reliability of accepted predictions and its contribution to end-to-end performance.

## Footer

Include the selected threshold, data source, confidentiality text and slide number 7.

## Speaker notes

For standalone ML, every call requires a prediction. For hybrid classification, we can choose which predictions to accept. This changes the optimization objective and can lead to a different model being selected.