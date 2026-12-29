## References

- ID1_Evidence.xlsx — S3_LLM
- [GPT-5-mini execution diagnostics]
- [LLM-only classification notebook outputs]
- [MetLife reference slide: Linked STT + Voicebot: Surrender volume]
- [Corporate PowerPoint template, if available]

## Task

Create one editable PowerPoint slide explaining the current internal LLM implementation and its evaluation limitations.

## Content

Section label:
STT INTENT CLASSIFICATION | LLM APPROACH

Title:
Initial GPT-5-mini evaluation remains in progress

Subtitle:
GPT-5-mini | Skill-based classification | Internal implementation

## Visual style

- White 16:9 slide.
- Arial throughout.
- Left-aligned dark navy title, 28–30 pt bold.
- Small uppercase dark teal section label, 11 pt bold.
- Gray subtitle, 14 pt.
- Approximately 5% horizontal margins.
- Match the supplied three-card corporate reference.
- Use generous whitespace and restrained shapes.
- Avoid alarm-style graphics and excessive red.

## Layout

Create three equally sized KPI cards across the upper content area.

Card 1:
[Total eligible calls]
Evaluated transcripts

Card 2:
[Valid prediction count]
Valid predictions

Card 3:
[Completion percentage]
Prediction completion rate

Use large dark navy numbers with smaller explanatory labels.

## Lower-left section

Header:
LLM execution results

Create one horizontal stacked bar chart illustrating the distribution of unique calls:

- Valid predictions: teal #007D78.
- Invalid predictions: muted amber.
- Missing predictions: light gray-blue #CBD9DC.

Display counts and percentages directly on or beside each segment.

Ensure categories are mutually exclusive and sum to the total number of eligible calls.

## Lower-right section

Create a subtle rectangular information panel.

Uppercase teal heading:
EVALUATION STATUS

Include:

- Accuracy among valid predictions, if available.
- Number of successful predictions used for that calculation.
- Main execution limitation.

Do not combine failed requests and missing predictions without verifying their relationship.

## Bottom takeaway

Inference failures currently prevent a reliable assessment of the model's classification capabilities.

## Footer

Include the source, confidentiality text and slide number 3.

## Speaker notes

We implemented the skill-based classification workflow using GPT-5-mini. However, incomplete inference affected the evaluation. We need to resolve these operational issues before drawing conclusions about the model's classification quality.

Do not fabricate missing results or present incomplete execution as a reliable model benchmark.