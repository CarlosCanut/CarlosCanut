## References

- ID1_Evidence.xlsx — S4_Local
- [Standalone ML experiment ranking]
- [ML-only evaluation results]
- [MetLife reference slide: ML solution achieves 62.92% accuracy]
- [Corporate PowerPoint template, if available]

## Task

Create one editable PowerPoint slide presenting the best-performing fully local ML classification approaches.

Follow the ranked-table reference slide as closely as possible.

## Content

Section label:
STT INTENT CLASSIFICATION | LOCAL ML APPROACH

Title:
In-house ML achieves 62.92% accuracy

Verify the reported accuracy against the supplied evidence.

Subtitle:
TF-IDF text representation | Traditional machine learning | Previously unseen calls

## Visual style

- White background, 16:9.
- Arial throughout.
- Dark navy #172B36 title, 28–30 pt bold.
- Uppercase dark teal section label, 11 pt bold.
- Gray subtitle, 14 pt.
- Approximately 5% horizontal margins.
- Preserve substantial whitespace around the table.
- Match the reference slide's table proportions and formatting.

## Main table

Create a large editable table occupying approximately 90% of slide width.

Columns:

| Method | Feature representation | Accuracy | Macro F1 |

Show the top three existing ranked configurations.

Use small circular ranking indicators next to the method names:

- First: muted gold.
- Second: muted silver.
- Third: muted bronze.

Table styling:

- Dark slate #263D46 header.
- White bold header labels, 14 pt.
- Alternating white and very light gray rows.
- Thin horizontal dividers.
- Left-aligned method and feature names.
- Center-aligned numerical values.
- Body text 14–16 pt.
- Highlight the selected model using bold text.

The previously selected model was a calibrated Linear SVM using Sudachi word features and keywords.

Verify the selected configuration and reported 62.92% accuracy.

Preserve the original experiment selection ranking.

Only display comparable performance results from previously unseen calls. If these are unavailable for alternative models, show the original shortlist and a separate performance summary for the selected model.

## Below the table

Add two concise metric explanations:

Accuracy — Percentage of calls assigned the correct intent.

Macro F1 — Balance of precision and recall across evaluated intents, giving each intent equal importance.

## Bottom takeaway

Use a wide white rectangular callout with a subtle gray border, matching the reference slide.

Text:
The local classifier establishes an independent performance baseline without requiring LLM inference.

## Footer

Include evaluation sample size, source reference, confidentiality text and slide number 4.

## Speaker notes

We compared several traditional machine learning configurations to determine how accurately we could classify customer intent using an entirely local solution. Accuracy measures overall performance, while macro F1 helps us understand performance across the different intent categories.