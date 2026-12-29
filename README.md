## References

- ID1_Evidence.xlsx — S5_Intent
- [Per-class prediction results]
- [Correct and incorrect predictions chart]
- [MetLife reference slide: How many surrenders per day?]
- [Corporate PowerPoint template, if available]

## Task

Create one editable PowerPoint slide showing where the selected standalone ML model succeeds and where it makes mistakes.

Replicate the stacked-column chart and right-hand KPI panel layout of the supplied reference slide.

## Content

Section label:
STT INTENT CLASSIFICATION | ML PERFORMANCE

Title:
Classification performance varies across customer intents

Subtitle:
Standalone ML | Correct and incorrect predictions by actual ID1 category

## Visual style

- White background, 16:9.
- Arial throughout.
- Dark navy title, 28–30 pt bold.
- Uppercase dark teal section label, 11 pt bold.
- Gray subtitle, 14 pt.
- Approximately 5% horizontal margins.
- Maintain generous whitespace.
- Use a 70/30 chart and information panel layout.

## Main visualization

Create a vertical stacked column chart using the 12 most frequent actual ID1 categories in the evaluation dataset.

Each column must represent the total number of calls belonging to that actual intent.

Stacked segments:

- Bottom: correctly classified calls, dark teal #007D78.
- Top: incorrectly classified calls, light gray-blue #CBD9DC.

The total height must equal the actual number of calls in that category.

Chart requirements:

- Sort categories by decreasing actual sample count.
- Display total calls above each column.
- Display correct prediction counts inside the teal segment when space permits.
- Use short intent names or ID1 identifiers.
- Start the vertical axis at zero.
- Use subtle gray gridlines.
- Place a two-item legend underneath the chart.
- Do not use a 100% stacked chart.
- Avoid overlapping or rotated labels where possible.

Legend:
Correct predictions | Incorrect predictions

If category names are too long, use horizontal stacked bars.

## Right-hand KPI panel

Uppercase teal heading:
LARGEST SOURCE OF ERRORS

Display:

[Intent name or ID]

[Number of missed calls]

[Recall percentage]

Supporting text:
[Correct predictions] out of [total actual calls] were correctly identified.

Use actual results.

## Chart explanation

Each column represents the actual number of calls for an intent. The teal proportion represents the percentage successfully identified for that category.

## Bottom takeaway

Classification errors are unevenly distributed across customer intents, highlighting opportunities for targeted improvements.

Only retain this statement if supported by the evidence.

## Footer

State that the chart displays the 12 most frequent evaluated intents and include their share of all evaluated calls.

Include slide number 5 and the corporate footer.

## Speaker notes

This visualization allows us to identify which customer intents the model recognizes reliably and which generate the most errors. The proportion of correctly classified calls within each category represents its recall.