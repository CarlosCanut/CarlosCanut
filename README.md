## References

- ID1_Evidence.xlsx — S1_Distribution
- [ID1 category distribution chart]
- [MetLife reference slide: How many surrenders per day?]
- [Corporate PowerPoint template, if available]

## Task

Create one editable PowerPoint slide explaining the available dataset and the classification problem.

## Content

Section label:
STT INTENT CLASSIFICATION | DATA OVERVIEW

Title:
35 of 94 intents have five or fewer calls

Subtitle:
Primary intent classification (ID1) | Full source dataset | 94 possible categories

## Visual style

- 16:9 widescreen.
- White background.
- Arial throughout.
- Small uppercase dark teal section label, 11 pt bold.
- Left-aligned dark navy title, 28–30 pt bold.
- Gray subtitle, 14 pt.
- Maintain approximately 5% horizontal margins.
- Preserve generous whitespace between title, subtitle, chart and footer.
- Use the same corporate layout as the reference slide.
- No decorative illustrations, gradients or unnecessary icons.

## Layout

Use the left 70% of the content area for a vertical column chart and the right 30% for a KPI panel.

Chart title:
Distribution of ID1 categories by available samples

X-axis:
Calls per category

Y-axis:
Number of categories

Use these values after verification:

| Calls per category | Categories |
|---|---|
| 0 | 9 |
| 1–5 | 26 |
| 6–10 | 11 |
| 11–20 | 17 |
| 21–50 | 17 |
| 51–100 | 8 |
| 101+ | 6 |

Chart formatting:

- First two columns in dark teal #007D78.
- Remaining columns in light gray-blue #CBD9DC.
- Display exact category counts above each column.
- Start the vertical axis at zero.
- Use subtle horizontal gridlines.
- No chart border or unnecessary legend.

## Right KPI panel

Use a white rectangular panel with a subtle gray border, minimal corner rounding and a very soft shadow.

Small uppercase teal label:
LOW-REPRESENTATION INTENTS

Large dark navy number, 32–36 pt bold:
37.2%

Supporting text:
35 out of 94 categories

Additional explanation:
9 categories have no examples.
26 categories have only 1–5 examples.

## Bottom takeaway

Limited representation across several intents constrains both model training and reliable performance evaluation.

## Footer

Use the supplied MetLife logo in the bottom-left corner, a small source reference, internal confidentiality text and slide number 1.

## Speaker notes

Our objective is to predict one primary customer intent from 94 possible categories. However, more than one-third of these categories have five or fewer available examples, creating an important limitation for model development and evaluation.