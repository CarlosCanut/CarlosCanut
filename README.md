## References

- ID1_Evidence.xlsx — S6_Routing
- [Selected routing model results]
- [Reference image: Correct and kept local / Wrong and routed confusion matrix]
- [MetLife corporate reference slides]
- [Corporate PowerPoint template, if available]

## Task

Create one editable PowerPoint slide explaining how ML confidence can determine which predictions should be retained locally and which should be delegated to an LLM.

## Content

Section label:
STT INTENT CLASSIFICATION | CONFIDENCE-BASED ROUTING

Title:
Which predictions should ML handle independently?

Subtitle:
Selected routing classifier | Confidence-based acceptance and escalation

## Visual style

- White background, 16:9.
- Arial throughout.
- Dark navy title, 28–30 pt bold.
- Uppercase dark teal section label, 11 pt bold.
- Gray subtitle, 14 pt.
- Approximately 5% horizontal margins.
- Match the corporate reference layouts.
- Use simple rectangular shapes, subtle borders and generous whitespace.

## Introduction

Include one short sentence above the visualization:

Predictions meeting the confidence threshold are retained locally. Remaining calls are delegated to the LLM.

## Main visualization

Use approximately 65% of the content area for a 2×2 routing outcome matrix.

Use four equally sized editable rectangular cells.

Rows:

- Original ML prediction correct.
- Original ML prediction incorrect.

Columns:

- Kept locally.
- Sent to LLM.

Populate the matrix exactly as follows:

Top-left:
Correct and kept locally
TN
[Number of calls]

Top-right:
Correct but sent to LLM
FP
[Number of calls]

Bottom-left:
Incorrect and kept locally
FN
[Number of calls]

Bottom-right:
Incorrect and sent to LLM
TP
[Number of calls]

Color coding:

- Correct and kept locally: medium teal.
- Correct but sent to LLM: pale gray-blue.
- Incorrect and kept locally: muted light red.
- Incorrect and sent to LLM: dark teal.

Use large bold counts, smaller descriptive labels and small TP/TN/FP/FN identifiers.

Use white text on dark cells and dark text on light cells.

Define the positive event as an ML error requiring escalation.

Use results from the selected routing model evaluated on previously unseen calls.

The supplied matrix screenshot is a visual reference only. Do not reuse its numbers or confidence threshold.

## Right-hand panel

Display three vertically aligned metrics:

ML COVERAGE
[Percentage]
Calls handled independently.

SELECTIVE ACCURACY
[Percentage]
Reliability of accepted predictions.

ERROR CAPTURE RATE
[Percentage]
Potential ML mistakes escalated.

Use dark navy numbers and small uppercase teal labels.

## Bottom takeaway

Confidence-based routing allows us to retain reliable predictions while escalating potential classification errors.

## Footnote

An escalated error represents an opportunity for correction. Successful correction depends on the LLM.

## Footer

Include the corporate footer and slide number 6.

## Speaker notes

We are evaluating the routing decision separately from intent classification. Our objective is to retain correct predictions locally while identifying as many potential mistakes as possible before they become final decisions.