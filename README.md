## References

- ID1_Evidence.xlsx — S8_Scenarios
- ID1_Evidence.xlsx — S3_LLM
- [Projected hybrid comparison chart]
- [Business team's 90% benchmark]
- [MetLife ranked-table and KPI card reference slides]
- [Corporate PowerPoint template, if available]

## Task

Create one editable PowerPoint slide explaining the estimated contribution of hybrid classification under different LLM performance assumptions.

This is the main business results slide.

## Content

Section label:
STT INTENT CLASSIFICATION | PROJECTED HYBRID PERFORMANCE

Title:
How much could hybrid classification improve results?

Subtitle:
Projected scenarios | Independently selected routing configurations

## Visual style

- White background, 16:9.
- Arial throughout.
- Dark navy title, 28–30 pt bold.
- Uppercase dark teal section label, 11 pt bold.
- Gray subtitle, 14 pt.
- Approximately 5% horizontal margins.
- Use the corporate ranked-table style.
- Use restrained colors highlighting gains and losses.
- Preserve clean whitespace.

## Upper section

Create an editable comparison table.

| LLM accuracy | ML coverage | Selective accuracy | Hybrid accuracy | Improvement |
|---|---|---|---|---|
| 80% | Verified value | Verified value | 83.20% | +3.20 pp |
| 85% | Verified value | Verified value | 85.58% | +0.58 pp |
| 90% | Verified value | Verified value | 89.24% | -0.76 pp |

Verify these figures against the supplied evidence.

Use each scenario's corresponding selected model and threshold.

Do not assume identical ML coverage across scenarios.

Highlight positive improvements in dark teal and negative improvements in muted red.

Visually distinguish the 90% scenario as the business benchmark.

## Lower section

Create three equally sized rectangular KPI cards with subtle gray borders and shadows.

Small section heading:
Expected impact per 10,000 calls

Card 1:
+320
Additional correct classifications
80% LLM scenario

Card 2:
+58
Additional correct classifications
85% LLM scenario

Card 3:
−76
Fewer correct classifications
90% LLM scenario

Recalculate these figures if the verified projections differ.

## Bottom takeaway

Hybrid classification shows potential under the 80% and 85% scenarios. Further improvements are required to demonstrate an advantage against the 90% benchmark.

## Footnotes

Projections assume the same expected LLM accuracy across confidence groups.

Current GPT-5-mini execution remains incomplete and cannot yet provide a reliable end-to-end comparison.

## Footer

Include the source, confidentiality text and slide number 8.

## Speaker notes

We evaluated several hypothetical LLM performance levels to understand how the contribution of ML changes. At 80% LLM accuracy, the projected improvement is 320 additional correct classifications per 10,000 calls. At the 90% benchmark, the current routing configuration would marginally reduce performance, highlighting the need for additional optimization and validation.