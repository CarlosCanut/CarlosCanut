# Task: Implement and evaluate full LLM and hybrid SVM + LLM classification pipelines

## References

All reference files are located in the same local project folder.

R1 - Japanese skill Markdown: <filename.md>
R2 - English skill Markdown: <filename.md>
R3 - Existing TF-IDF + SVM notebook: <filename.ipynb>
R4 - Existing experiments notebook: <filename.ipynb>
R5 - Local PII masking snippet: <filename>

R6 - Internal LLM endpoint cURL:

```bash
# PASTE THE CURL COMMAND HERE
# Replace actual credentials and customer information with placeholders.
```

The following system prompt has already been generated and is located in the same project folder:

- intent_system_ja.md

Use this file as the production system prompt for every LLM classification request.

The English version exists exclusively for human understanding and must never be included in the LLM requests.

Derive the dataset location, data loading methodology, preprocessing, classification target, label mapping and dataset splits from the existing notebooks.

Do not require additional configuration files or unnecessary references.

The only LLM inference parameter I want to manually configure is the input token budget per batch.

---

# 1. Project objective

I currently have a working TF-IDF + SVM classification model that predicts the primary customer intent from Japanese insurance call transcriptions.

I want to evaluate three different classification approaches under comparable conditions.

## Approach A — Existing TF-IDF + SVM

The existing machine learning classification pipeline.

This implementation already exists and works.

Only append a final evaluation and visualisation section.

## Approach B — Full LLM

Use the existing TEST dataset exclusively and classify every eligible transcription using an internal LLM endpoint.

Before sending any transcription to the LLM:

1. Apply the appropriate existing preprocessing.
2. Replace personally identifiable information with placeholders using the local implementation from R5.
3. Calculate the estimated token consumption.
4. Generate batches containing multiple complete transcriptions.
5. Execute independent LLM requests.
6. Parse and validate the predictions.
7. Save the predictions.
8. Evaluate the results.

This notebook will also contain a small experiment to compare different batch token budgets.

## Approach C — Hybrid TF-IDF + SVM and LLM

Run the existing SVM classification methodology.

Accept predictions satisfying the existing confidence threshold.

Route the remaining transcriptions to the LLM.

The LLM fallback must use exactly the same preprocessing, masking, system prompt, batch generation, endpoint implementation and output validation as the full LLM solution.

Save the SVM predictions and the LLM predictions separately before combining the final results.

Evaluate the combined predictions using the same evaluation methodology as the other approaches.

---

# 2. Required deliverables

## Existing notebook

R3 - Existing TF-IDF + SVM notebook.

Append only the final evaluation and visualisation section.

## New notebook 1

01_Full_LLM.ipynb

## New notebook 2

02_Hybrid_SVM_LLM.ipynb

Do not generate additional notebooks.

Do not generate additional Python modules unless absolutely necessary.

Do not generate a complex project architecture.

Do not introduce LangGraph, autonomous agents, orchestration frameworks, unnecessary classes or external services.

The objective is to create straightforward experimentation notebooks that I can read, understand, modify and execute cell by cell.

---

# 3. Important implementation philosophy

This document contains detailed implementation requirements because I want the resulting notebooks to be simple.

The notebooks themselves should remain concise.

Prioritise:

- Readability.
- Simplicity.
- Transparency.
- Maintainability.
- Reproducibility.
- Ease of experimentation.
- Minimal unnecessary abstraction.
- Minimal computational overhead.
- Minimal token consumption.
- Minimal external API calls.

Use straightforward Python and Pandas operations where appropriate.

Follow the existing project conventions in R3 and R4.

Avoid:

- Excessive helper functions.
- Generic pipeline frameworks.
- Complex configuration dictionaries.
- Configuration classes.
- Unnecessary object-oriented programming.
- Excessive error-handling abstractions.
- Classes wrapping simple operations.
- Multiple layers of function calls.
- Hidden processing logic.
- Overly engineered logging systems.
- External experiment tracking frameworks.
- Unnecessary dependencies.
- Additional configuration files.
- Unnecessary duplicated calculations.

Keep the actual data processing visible in notebook cells.

For example, I want to be able to directly see:

- How the dataset is filtered.
- How the TEST dataset is selected.
- How PII is masked.
- How the token count is calculated.
- How batches are generated.
- How the LLM is called.
- How predictions are validated.
- How predictions are assigned back to the DataFrame.
- How metrics are calculated.
- How charts are generated.

Use a helper function only when it genuinely improves readability or avoids substantial repetition.

Appropriate examples include:

- The existing PII masking function.
- Token counting.
- Batch generation.
- Calling the LLM.
- Parsing and validating the repeated LLM responses.

Keep these functions short and easy to understand.

Do not wrap an entire notebook pipeline in a single function.

Both new notebooks should be independently executable after the required references and the SVM placeholder are supplied.

Do not depend on the execution state of another notebook.

---

# 4. Inspect the existing project before implementation

Before writing any notebooks, inspect the relevant source cells from R3 and R4.

Understand the following:

- Dataset location.
- Dataset loading methodology.
- Original column names.
- Transcription column.
- Ground-truth label column.
- Customer contact identifier.
- Classification unit.
- Label encoding.
- Intent ID representation.
- Classification hierarchy.
- Data cleaning methodology.
- Existing preprocessing.
- Existing filtering.
- Existing exclusions.
- Duplicate handling.
- Grouping methodology.
- TRAIN, VALIDATION and TEST assignments.
- Random seeds.
- Rare-class handling.
- Existing TF-IDF implementation.
- Existing SVM implementation.
- Existing calibration methodology.
- Confidence score calculation.
- Acceptance threshold.
- Existing evaluation methodology.

Do not assume column names or dataset structure.

Use the actual implementation as the source of truth.

Inspect notebook source code selectively.

Avoid reading unnecessary stored outputs, embedded images or entire datasets into your context.

Do not print raw customer conversations or sensitive customer information.

Before implementing, briefly explain the identified data flow and the files that will be created or modified.

Then proceed with the implementation without waiting for unnecessary confirmation.

---

# 5. Dataset consistency and evaluation methodology

This is a critical requirement.

All classification approaches must remain comparable.

Use the same initial data and the same existing dataset preparation methodology implemented in R3 and R4.

## 5.1 Preserve the original dataset splits

Preserve the existing:

- TRAIN assignment.
- VALIDATION assignment.
- TEST assignment.
- Grouping by contact ID.
- Grouping of duplicate or normalised transcriptions.
- Random seeds.
- Filtering conditions.
- Rare-class treatment.
- Class exclusions.
- Data leakage prevention methodology.

If the existing notebooks use saved split assignments, reuse those assignments.

If the existing notebooks reconstruct the split programmatically, reproduce the same deterministic methodology.

Do not create a new random split.

Do not approximate the original split using percentages.

Do not rebalance the dataset.

Do not change the existing rare-class treatment.

Do not move records between splits.

Do not split the data again after PII masking.

If R3 and R4 disagree about actual dataset membership, investigate the discrepancy before implementing paid inference.

## 5.2 Full LLM dataset

The full LLM notebook must exclusively process the existing TEST dataset.

Do not classify TRAIN data.

Do not classify VALIDATION data.

Do not use TRAIN or VALIDATION transcriptions in the LLM requests.

If the entire dataset needs to be loaded to reproduce the existing splits, select TEST immediately after the original split assignment is available.

All subsequent LLM operations must work exclusively on TEST.

This includes:

- Preprocessing for LLM inference.
- PII masking.
- Token counting.
- Batch generation.
- Batch experiments.
- LLM inference.
- Prediction exports.
- Final evaluation.

Keep the ground-truth labels separate from the inference inputs.

Never include ground-truth labels in the LLM prompt.

Never derive the complete valid intent taxonomy solely from TEST labels.

## 5.3 Hybrid dataset

The hybrid notebook must preserve the existing SVM methodology.

Use TRAIN, VALIDATION and TEST according to their original purpose.

Reuse the existing fitted model, preprocessing, calibration and selected confidence threshold.

Do not retrain or optimise the SVM as part of this experiment.

For the final hybrid comparison, use the same TEST population as the full LLM solution.

Only TEST transcriptions rejected by the SVM confidence threshold should be sent to the LLM for the final evaluation.

Do not spend additional LLM tokens on TRAIN or VALIDATION unless explicitly required by the existing project and separately authorised.

## 5.4 Record identification

Use a stable and unique local record identifier.

If ContactId is not unique at the classification unit, create an appropriate local row identifier while preserving the original relationship.

Maintain the original input ordering.

Do not use customer identifiers as part of the LLM requests.

Ensure that the original TEST dataset, final predictions and evaluation labels remain correctly aligned.

Before final evaluation, verify:

- Original TEST sample count.
- Final prediction row count.
- Number of unique record identifiers.
- Number of missing predictions.
- Number of duplicated predictions.
- Exact correspondence of original and final record identifiers.

Every original TEST record must remain accounted for, including unsuccessful or blocked predictions.

---

# 6. Existing SVM notebook — append-only modification

R3 is an already working notebook.

This notebook must remain unchanged except for the final evaluation section.

## Strict requirements

Do not modify any existing:

- Code cells.
- Markdown cells.
- Imports.
- Functions.
- Variables.
- Data loading logic.
- Preprocessing.
- Feature engineering.
- Model training.
- Model inference.
- Classification thresholds.
- Existing evaluation logic.
- Existing charts.
- Existing outputs.
- Cell ordering.
- Cell identifiers.
- Execution counts.
- Notebook metadata.

Do not execute the original training pipeline.

Do not retrain the model.

Do not add PII masking to the original SVM notebook.

Do not introduce additional configuration cells at the beginning.

Do not add an additional header to the existing notebook.

Do not restructure the existing notebook.

## Only permitted modification

Append one new final section at the very end of the existing notebook.

The section should be titled:

# Final Evaluation — Classification Performance by Intent and Category Size

Use the predictions and ground-truth variables already available in the notebook.

Identify their actual names from the implementation.

Use copies of existing DataFrames where necessary to avoid modifying the existing objects.

The appended section should contain the common evaluation and visualisation methodology defined later in this document.

Include any necessary additional imports and output paths only inside the appended section.

Save only the newly generated evaluation tables and charts.

Do not introduce additional row-level prediction exports into the existing SVM notebook.

If the existing notebook only evaluates certain samples, accurately identify and describe that evaluation population.

Do not silently present accepted predictions as the complete dataset.

Before completing the modification, verify that every original cell is still present, in the same order, with identical source, metadata and stored outputs.

Verify that the original notebook metadata is unchanged.

R4 must remain completely unchanged.

---

# 7. Structure and documentation of the new notebooks

Both new notebooks must have a clear, consistent and educational structure.

All notebook explanations should be written in English.

The Japanese customer transcriptions and Japanese system prompt must remain in Japanese.

## 7.1 Initial Markdown header

The first cell of each new notebook must be a Markdown cell containing:

1. Notebook title.
2. Short description of its objective.
3. A numbered step-by-step description of the pipeline.
4. A very brief explanation of each step.

Use a structure similar to the following.

### Full LLM notebook

```markdown
# Japanese STT Intent Classification — Full LLM

This notebook evaluates an internal LLM for classifying Japanese customer call transcriptions into predefined intent categories.

The evaluation uses the existing TEST dataset.

## Pipeline

1. Data loading — Load and select the original TEST population.
2. Preprocessing — Prepare Japanese transcriptions.
3. PII masking — Replace sensitive information with placeholders.
4. Token analysis — Calculate transcription token consumption.
5. Batch generation — Group complete transcriptions by token budget.
6. Batch experiment — Compare different token budgets.
7. Batch selection — Select the final token budget.
8. LLM inference — Classify all eligible TEST transcriptions.
9. Prediction export — Save and validate classification results.
10. Evaluation — Calculate classification metrics.
11. Visualisation — Analyse accuracy by category size.
```

### Hybrid notebook

```markdown
# Japanese STT Intent Classification — Hybrid SVM and LLM

This notebook combines an existing TF-IDF + SVM model with an LLM fallback for low-confidence predictions.

The objective is to evaluate classification performance while reducing the number of LLM requests.

## Pipeline

1. Data loading — Reproduce the existing dataset preparation.
2. SVM inference — Generate predictions and confidence scores.
3. Confidence routing — Separate accepted and rejected predictions.
4. SVM export — Save accepted SVM predictions.
5. PII masking — Protect sensitive fallback transcriptions.
6. Batch generation — Group fallback transcriptions.
7. LLM inference — Classify rejected transcriptions.
8. LLM export — Save LLM predictions.
9. Consolidation — Combine the two prediction sources.
10. Evaluation — Calculate overall classification metrics.
11. Visualisation — Analyse accuracy by category size.
```

Adapt the pipeline descriptions to the actual implementation.

## 7.2 Markdown explanations before every step

Every processing step must start with a Markdown cell.

The Markdown should explain:

- What the following code does.
- Why this operation is necessary.
- What the result represents.
- What I should inspect in the output, when relevant.

Keep explanations concise.

One or two short sentences are usually sufficient.

Example:

```markdown
## 3. PII Masking

Replace personally identifiable information with placeholders before sending transcriptions to the LLM. This preserves the surrounding conversation and helps maintain the information required for intent classification.
```

Another example:

```markdown
## 6. Batch Size Experiment

Compare two predefined token budgets using the same sample of masked transcriptions. Inspect token consumption, processing time and response validity to select an appropriate batch size.

Running this cell will generate paid LLM requests.
```

Avoid excessive theoretical explanations.

The notebooks should be easy to navigate, understand and modify.

Ideally, each code cell should perform one clearly defined operation.

---

# 8. Output folder and run management

Create a simple output folder structure to organise the results of each notebook execution.

Use a straightforward editable run identifier.

Example:

```python
from pathlib import Path

RUN_ID = "run_001"

RUN_DIR = Path("outputs") / "full_llm" / RUN_ID

RUN_DIR.mkdir(parents=True, exist_ok=True)

print(RUN_DIR)
```

For the hybrid notebook, use:

```python
RUN_DIR = Path("outputs") / "hybrid" / RUN_ID
```

For the appended SVM evaluation section, use:

```python
RUN_DIR = Path("outputs") / "svm" / RUN_ID
```

Reuse an existing appropriate output directory in R3 if one is already available.

## Required behaviour

- Each notebook has its own output directory.
- Each execution can be identified using RUN_ID.
- Changing RUN_ID creates a new folder.
- Reusing the same RUN_ID in the same notebook overwrites the corresponding results.
- Running different notebooks with the same RUN_ID does not overwrite each other's results.
- Results are written progressively as each stage finishes.
- Previous runs remain available.
- Rerunning an evaluation cell does not trigger inference.
- Rerunning a chart cell does not trigger inference.

Do not automatically create a new timestamp every time the configuration cell is executed.

I want to control the run identifier manually.

## Expected output files

### Existing SVM notebook

- outputs/svm/run_001/summary.csv
- outputs/svm/run_001/per_intent.csv
- outputs/svm/run_001/by_support.csv
- outputs/svm/run_001/support_accuracy.png

### Full LLM notebook

- outputs/full_llm/run_001/pilot_results.csv
- outputs/full_llm/run_001/pilot_predictions.csv
- outputs/full_llm/run_001/chosen_budget.txt
- outputs/full_llm/run_001/full_llm_predictions.csv
- outputs/full_llm/run_001/requests.csv
- outputs/full_llm/run_001/summary.csv
- outputs/full_llm/run_001/per_intent.csv
- outputs/full_llm/run_001/by_support.csv
- outputs/full_llm/run_001/support_accuracy.png

### Hybrid notebook

- outputs/hybrid/run_001/svm_accepted.csv
- outputs/hybrid/run_001/llm_fallback.csv
- outputs/hybrid/run_001/hybrid_predictions.csv
- outputs/hybrid/run_001/routing_summary.csv
- outputs/hybrid/run_001/requests.csv
- outputs/hybrid/run_001/summary.csv
- outputs/hybrid/run_001/per_intent.csv
- outputs/hybrid/run_001/by_support.csv
- outputs/hybrid/run_001/support_accuracy.png

Save CSV files using UTF-8 encoding and without unnecessary DataFrame indices.

Preserve the original intent ID representation.

## Incremental saving

During LLM execution, update the relevant prediction CSV after each completed batch.

If multiple batches execute concurrently, use the main notebook thread to update the results.

Avoid multiple concurrent workers writing to the same file.

Maintain a simple in-memory DataFrame or list of predictions.

Overwrite the corresponding CSV with the latest available results.

If a batch fails, keep the successfully completed predictions and record the failure status.

Prevent duplicate rows when rerunning the same stage.

Do not accidentally combine previous execution results with newly generated predictions.

## No caching

Do not implement:

- Prediction caching.
- Request fingerprinting.
- Automatic resume mechanisms.
- Previous inference replay.
- Cross-notebook prediction reuse.
- Complex checkpointing frameworks.

When I explicitly rerun an LLM inference cell, I expect fresh LLM inference.

Previously generated CSV files can be loaded for evaluation and reporting without executing inference again.

---

# 9. Local PII masking — mandatory requirement

This requirement applies to every LLM request.

I currently cannot use Azure AI Language or any external PII masking service.

Use the local PII masking implementation provided in R5.

## 9.1 Review the masking reference

Inspect R5 and understand:

- Existing masking patterns.
- Normalisation methodology.
- Supported PII categories.
- Existing replacement placeholders.
- Processing order.
- Handling of Japanese text.
- Handling of Japanese spoken numbers.
- Existing exclusions.

Reuse the provided implementation as much as possible.

If the implementation detects spans, replace the corresponding sensitive values with the appropriate placeholders.

If the implementation already returns masked text, reuse its existing logic.

Do not introduce external dependencies or additional machine learning models.

Do not download models from Hugging Face.

Do not call Azure AI Language.

Do not send customer information to another service for masking.

## 9.2 Replace PII with placeholders

The objective is to preserve the context required to identify customer intent while removing the actual sensitive values.

For example, an illustrative original transcription could be:

```text
私の電話番号は090-0000-0000です。登録電話番号を変更したいです。
```

The masked transcription could become:

```text
私の電話番号は[PHONE]です。登録電話番号を変更したいです。
```

Another illustrative example:

```text
契約者の山田太郎です。住所変更をお願いします。
```

Could become:

```text
契約者の[PERSON]です。住所変更をお願いします。
```

Use the actual placeholders provided in R5.

Do not introduce a different naming convention unnecessarily.

Preserve:

- Customer intent.
- Relevant business terminology.
- Speaker roles.
- Negations.
- Customer corrections.
- Sentence relationships.
- Relevant Japanese context.
- Chronological order.

Avoid removing entire sentences simply because they contain PII.

Avoid replacing every number indiscriminately.

## 9.3 Processing order

For the full LLM notebook:

1. Load the original dataset.
2. Select the original TEST population.
3. Apply the relevant preprocessing.
4. Apply local PII masking.
5. Validate the masked records.
6. Calculate token consumption.
7. Generate batches.
8. Send the masked transcriptions to the LLM.

For the hybrid notebook:

1. Run the existing SVM methodology using its original input representation.
2. Separate accepted and rejected predictions.
3. Save accepted predictions.
4. Apply local PII masking to the rejected transcriptions.
5. Validate the masked records.
6. Calculate token consumption.
7. Generate batches.
8. Send the masked transcriptions to the LLM.

## 9.4 Mandatory validation before calling the LLM

Create a clearly identifiable masked transcription column.

For example:

```python
df["masked_transcript"]
```

Maintain a masking status for each record.

Construct a narrow DataFrame containing only:

- Local row identifier.
- Masked transcription.
- Masking status.

Use only that prepared DataFrame for LLM batch generation.

Immediately before constructing the outbound request, validate that:

- The masking operation has been performed.
- The masking status is successful.
- The masked transcription is available.
- The masked transcription is not empty.
- The record is eligible for inference.
- The outgoing text passes the applicable local residual PII checks from R5.

Never fall back to the original unmasked transcription.

Do not use logic such as:

```python
masked_text = masked_text or original_text
```

Do not use:

```python
df["masked_transcript"].fillna(df["original_transcript"])
```

If masking fails, retain the record and assign an appropriate failure or review status.

Do not send that record to the LLM.

This requirement applies to:

- Batch size experiments.
- Full LLM inference.
- Hybrid LLM inference.
- Any retry.
- Any connectivity test involving transcription text.

If R5 is unavailable or cannot be executed safely using local processing, stop the affected inference step with a clear explanation and complete the remaining independent implementation.

Do not claim that pattern-based masking guarantees complete removal of every possible identifier.

## 9.5 Sensitive data handling

Do not include raw customer transcriptions, masked customer transcriptions, sensitive identifiers, request bodies or unredacted API responses in:

- Logs.
- Prediction CSVs.
- Evaluation CSVs.
- Notebook outputs.
- Error messages.
- Charts.

Use aggregate statistics and synthetic Japanese examples when demonstrating the masking behaviour.

---

# 10. LLM endpoint implementation

I am using an internal in-house LLM endpoint.

The cURL command is provided in R6.

Implement a simple Python function for calling the endpoint.

The implementation should be equivalent to:

```python
def call_llm(masked_batch):
    ...
```

## 10.1 Endpoint configuration

Translate the provided cURL into the appropriate Python HTTP request.

Use the existing HTTP library available in the environment.

Keep the implementation straightforward.

Place the following fixed parameters directly inside the HTTP request within the function:

- Endpoint URL.
- HTTP method.
- Required headers.
- API version.
- Model identifier.
- Deployment identifier.
- Request structure.
- Generation parameters.
- Timeout.
- Any other required parameters from the existing cURL.

Preserve the actual authentication mechanism from R6.

If authentication credentials are required, resolve the secret directly in the relevant header expression using the existing approved secret source.

Never store real credentials directly in the notebook or its outputs.

Do not create:

- An LLM configuration class.
- An LLM configuration dictionary outside the function.
- A separate endpoint configuration cell.
- A large list of configurable model parameters.
- A new configuration JSON file.
- A generic model provider abstraction.

I want to be able to inspect the function and immediately understand how the API is being called.

I do not need to experiment with:

- Temperature.
- Top-p.
- Model type.
- Model version.
- Different endpoints.
- Different system prompts.
- Different API configurations.

Use the original cURL configuration.

The only inference parameter I want to experiment with is the input token budget per batch.

## 10.2 System prompt

Load the following file:

```python
from pathlib import Path

SYSTEM_PROMPT = Path(
    "intent_system_ja.md"
).read_text(encoding="utf-8")
```

Use this exact system prompt for every classification request.

Do not modify the system prompt dynamically.

Do not append additional English instructions.

Do not send the English system prompt.

Do not send the original skill files.

Do not include the original filenames in the request.

Do not include previous LLM responses.

Do not include customer identifiers.

Do not include expected labels.

Do not include SVM predictions or confidence scores.

Every request must be independent.

## 10.3 Request format

The LLM should receive a compact JSON array containing masked Japanese transcription strings.

Example:

```json
["引っ越したので登録住所を変更したいです。","住所を変更したいわけではなく、今の登録内容を確認したいです。"]
```

Use compact JSON serialization.

For example:

```python
json.dumps(
    texts,
    ensure_ascii=False,
    separators=(",", ":")
)
```

Only the masked transcription strings should be included in the user message.

The local Python code must maintain the corresponding ordered record identifiers.

Adapt the system and user message structure to the actual cURL implementation.

Do not assume that the endpoint supports an OpenAI-compatible API.

Do not add unsupported generation parameters or response schemas.

## 10.4 Expected response

The model should return exclusively the intent IDs.

Example:

```json
["001","034"]
```

For a single transcription:

```json
["001"]
```

These are illustrative IDs only.

Use the actual valid business intent IDs.

Predictions should be returned in the same order as the corresponding input transcriptions.

Do not request:

- Explanations.
- Reasoning.
- Confidence scores.
- Probabilities.
- Category descriptions.
- Customer identifiers.
- Additional classification fields.
- Generated Excel files.

## 10.5 Response parsing

Inspect R6 and any existing relevant API implementation to understand how to extract the LLM response.

If the complete response structure cannot be determined from the provided references, keep the response extraction logic simple, visible and easy to adjust.

Do not invent unsupported API response fields.

Do not make additional real endpoint calls to discover the response format.

Extract actual token usage whenever the endpoint provides it.

When actual usage is unavailable, clearly distinguish local estimates from measured values.

## 10.6 Output validation

Before assigning the response to the original records, verify that:

1. The model returned valid JSON.
2. The parsed prediction content is a list.
3. The number of predictions equals the number of input transcriptions.
4. Every prediction is a string.
5. Every prediction belongs to the allowed intent taxonomy.
6. No prediction is empty.
7. No prediction is null.
8. Leading zeros are preserved.

Repeated intent IDs are valid.

If any structural validation fails, mark the complete affected batch as invalid.

Do not silently:

- Truncate response arrays.
- Pad missing predictions.
- Align incomplete arrays.
- Sort predictions.
- Remove duplicate intent IDs.
- Guess missing predictions.

Use the original ordered local record identifiers to map the valid predictions back to the corresponding records.

When requests execute concurrently, preserve the mapping between each request and its input batch.

Restore the original dataset order before exporting results.

Document that an ID-only response cannot independently detect a same-length permutation of otherwise valid predictions.

## 10.7 Request execution

Use bounded concurrency for independent requests if supported by the internal endpoint.

A reasonable initial implementation is two concurrent requests.

Keep this as a fixed implementation detail.

Avoid unnecessary complexity and configuration.

Do not implement automatic retry loops that could generate unexpected costs.

Disable hidden retries where applicable.

If a request fails, record its status and preserve the remaining successful results.

Do not automatically call another LLM to correct invalid outputs.

---

# 11. Token-based dynamic batch generation

The LLM inference should process multiple independent transcriptions per request.

The batch size should be determined by the number of input tokens.

It should not depend exclusively on a fixed number of transcriptions.

Japanese STT transcriptions can vary significantly in length.

Some calls may contain a few hundred tokens.

Other calls may contain several thousand tokens.

## 11.1 Token counting

Use an approved locally available tokenizer compatible with the target model when available.

Do not download additional models or tokenizers without authorisation.

If an exact tokenizer is unavailable, use a conservative local estimate suitable for Japanese text and clearly indicate that the results are estimates.

Do not use an English-specific characters-per-token assumption for Japanese.

Calculate token consumption after preprocessing and PII masking.

Display a simple table containing:

- Number of eligible transcriptions.
- Minimum transcription tokens.
- Mean transcription tokens.
- Median transcription tokens.
- P75.
- P90.
- P95.
- P99.
- Maximum transcription tokens.
- System prompt tokens.

## 11.2 Batch token budget

The configurable input batch budget represents the maximum desired number of tokens occupied by the serialized masked transcription array.

Account separately for:

- System prompt tokens.
- Intent taxonomy tokens included in the system prompt.
- Message formatting overhead.
- JSON formatting overhead.
- Expected output tokens.
- Safety margin.
- Actual model context limit.
- Actual maximum generation length.

The selected input batch budget must never be directly assigned to the endpoint's output token parameter.

For a normal batch:

```text
serialized_input_tokens <= selected_batch_token_budget
```

Additionally:

```text
system_prompt_tokens
+ serialized_input_tokens
+ message_overhead
+ reserved_output_tokens
+ safety_margin
<= model_context_limit
```

Verify the complete assembled request before dispatch.

## 11.3 Batch generation methodology

Use a simple deterministic packing approach.

1. Start with an empty batch.
2. Read the next complete masked transcription.
3. Calculate the token consumption.
4. Check whether adding it would exceed the selected token budget.
5. If it fits, add the complete transcription.
6. If it does not fit, close the current batch.
7. Start a new batch with the complete transcription.
8. Continue until all eligible records are processed.

Preserve the original order.

Avoid splitting a transcription across multiple requests.

Do not truncate a transcription simply because there is insufficient remaining space in the current batch.

If a transcription is larger than the selected soft batch budget but fits within the actual endpoint context limit, process it independently in a single-record batch.

Track the number of these exceptions.

If a single transcription exceeds the actual hard model limit, use the approved project shortening policy if one exists.

If shortening is permitted:

- Shorten only the masked transcription.
- Preserve the initial customer request.
- Preserve relevant final clarifications.
- Prefer complete speaker turns or sentence boundaries.
- Add a clear omission marker.
- Recalculate the token consumption.
- Revalidate the masking.
- Record that truncation occurred.

If the transcription cannot safely fit, retain it with a review status.

Do not silently discard records.

Do not split a customer conversation into independent classification decisions.

Do not truncate the intent taxonomy or system prompt to make a batch fit.

---

# 12. Notebook 1 — Full LLM classification

Create:

01_Full_LLM.ipynb

This notebook must contain the complete LLM-only classification workflow.

## Step 1 — Load and select TEST data

Reproduce the existing data loading and split methodology from R3 and R4.

Select only the original TEST dataset.

Display:

- Number of TEST records.
- Number of unique classification records.
- Missing transcriptions.
- Duplicate record identifiers.
- Missing labels when applicable.

Keep reference labels separate from the LLM inference inputs.

## Step 2 — Preprocessing and local PII masking

Apply the methodology described in Section 9.

Display:

- Total records processed.
- Successfully processed records.
- Empty transcriptions.
- Records blocked by masking validation.
- Eligible LLM records.

Do not display real customer text.

## Step 3 — Token analysis

Generate the token distribution table described in Section 11.

Use the results to understand how the transcriptions are distributed and how feasible the planned batch budgets are.

## Step 4 — Define the endpoint and batch generation

Implement the simple LLM calling function using R6.

Implement the token-based batch generation methodology.

Keep both operations easy to inspect.

Do not execute paid requests during the function definition.

## Step 5 — Small batch size experiment

This is the only notebook where the batch size experiment should be performed.

The objective is to compare a small number of predefined batch token budgets while keeping inference costs low.

Use the following starting values:

```python
BATCH_TOKEN_CANDIDATES = [4096, 8192]
```

If these budgets are incompatible with the actual endpoint context limit, use two smaller feasible values.

Do not create a large hyperparameter optimisation experiment.

Do not experiment with different:

- LLM models.
- Temperatures.
- System prompts.
- Languages.
- Taxonomy formats.
- Output formats.
- SVM thresholds.
- Concurrency values.

Only compare the batch input token budget.

### Experiment sample

Use a small reproducible sample of up to 24 eligible masked TEST transcriptions.

Select the sample using a fixed random seed and transcription token lengths.

Use the same sample and the same ordering for both candidate budgets.

Make sure that the sample contains a reasonable variety of transcription lengths.

Do not select samples based on their true intent labels.

Do not examine TEST labels or classification correctness during the batch selection process.

The experiment should focus on:

- Token consumption.
- Number of requests.
- Processing time.
- Output validity.
- Successful classification coverage.
- Operational reliability.

Keep the complete pilot within approximately:

- 12 total API requests.
- 120,000 estimated total tokens, including repeated system prompts and reserved output.

These limits apply across both candidates together.

Calculate the expected workload locally before sending requests.

Reduce the common sample size if necessary.

If the two candidate budgets produce identical request batches, skip the redundant experiment and explain why.

Do not spend additional tokens unnecessarily.

### Experiment implementation

Implement the actual experiment in one simple and understandable code cell.

A short loop over the predefined candidate token budgets is sufficient.

Use the same batch generation and LLM inference functions that will be used in the final classification.

The experiment should:

1. Generate batches for the candidate token budget.
2. Execute the requests.
3. Validate the responses.
4. Aggregate the metrics.
5. Save the pilot predictions.
6. Save the experiment comparison.
7. Display the resulting comparison DataFrame.

The output should contain one row per candidate budget.

Example columns:

| Metric | Description |
|---|---|
| batch_token_budget | Selected candidate token budget |
| total_samples | Number of transcriptions evaluated |
| total_requests | Number of LLM requests |
| avg_samples_per_request | Average transcriptions per request |
| max_samples_per_request | Maximum transcriptions in one request |
| input_tokens | Total input tokens |
| output_tokens | Total output tokens |
| total_tokens | Total consumed tokens |
| tokens_per_sample | Average tokens per transcription |
| execution_time_sec | Total execution time |
| valid_predictions | Number of structurally valid predictions |
| invalid_predictions | Number of invalid or missing predictions |
| valid_coverage | Percentage of valid predictions |
| oversized_samples | Number of individual oversized transcriptions |

Clearly identify estimated token values when actual endpoint usage is unavailable.

Do not confuse valid response coverage with classification accuracy.

Do not calculate pilot accuracy using TEST labels while selecting the token budget.

The purpose of this pilot is operational optimisation.

If TEST correctness is used to choose the batch size, the resulting classification evaluation must be described as exploratory.

Save:

- pilot_results.csv
- pilot_predictions.csv

Keep pilot results separate from the final classification results.

## Step 6 — Manual selection of the final token budget

Immediately after the experiment code cell, create a single editable code cell.

There must be no additional code or Markdown cell between the experiment and this selection cell.

Explain both cells together in the preceding Markdown explanation.

The selection cell should contain only:

```python
BATCH_TOKEN_BUDGET = 8192
```

I will manually change this value after inspecting the experiment results.

Do not automatically select the best candidate.

Do not introduce a complex configuration object.

Do not introduce additional model parameters or execution flags.

This should be the only LLM inference setting I need to modify.

## Step 7 — Preview the complete workload

After I select the final token budget, generate the complete batch plan locally.

Display:

- Selected token budget.
- Total TEST records.
- Eligible records.
- Blocked records.
- Estimated number of requests.
- Average transcriptions per request.
- Maximum transcriptions per request.
- Estimated total input tokens.
- Estimated output token allowance.
- Number of oversized records.

Save the selected value to:

chosen_budget.txt

Do not call the LLM in this preview cell.

## Step 8 — Execute full LLM inference

Create an independent code cell for executing the final classification.

Add a clear preceding Markdown warning explaining that running this cell generates paid inference requests.

Use all eligible TEST transcriptions.

Use the manually selected BATCH_TOKEN_BUDGET.

Use the Japanese system prompt.

Use the same local masking checks.

Use the same internal endpoint implementation.

Use fresh inference for the final evaluation, including the records previously used in the pilot.

Do not reuse the pilot predictions.

Do not execute the batch size experiment again.

Do not execute multiple complete inference runs.

Save predictions progressively as batches finish.

## Step 9 — Export predictions

Generate:

full_llm_predictions.csv

Suggested columns:

- row_key
- split
- llm_prediction
- final_prediction
- prediction_source
- status
- batch_id
- truncated

Preserve any additional non-sensitive fields necessary for the existing evaluation methodology.

Do not include raw customer transcriptions or masked customer transcriptions.

Keep failed and blocked samples accounted for.

Verify that the resulting DataFrame contains exactly the same TEST record identifiers as the original TEST population.

Freeze the final predictions before joining them with the ground-truth labels.

## Step 10 — Final evaluation

Execute the common evaluation methodology defined in Section 14.

The final evaluation must operate exclusively on the final predictions using the manually selected batch size.

Exclude pilot predictions from the final metrics.

---

# 13. Notebook 2 — Hybrid SVM and LLM classification

Create:

02_Hybrid_SVM_LLM.ipynb

## Step 1 — Load data

Reproduce the same original data loading, preprocessing and split methodology used in R3 and R4.

Preserve the existing model input representation.

Do not modify the SVM input preprocessing to match the LLM masking methodology unless that is already part of the original SVM pipeline.

## Step 2 — Existing SVM inference

I already have a working TF-IDF + SVM implementation.

Leave a clearly identifiable placeholder cell where I can insert my existing SVM inference code.

Inspect R3 and R4 to understand the exact variable names and expected outputs.

Adapt the surrounding implementation to the existing approach.

The placeholder should be similar to:

```python
# ============================================================
# START - INSERT EXISTING TF-IDF + SVM INFERENCE CODE HERE
# ============================================================

# Expected input:
# df_input with one record per transcription.

# Expected output:
# df_svm containing:
#
# row_key
# svm_prediction
# svm_score
# svm_accepted
#
# Optional existing fields:
#
# svm_top1_probability
# svm_top2_probability
# svm_margin

raise NotImplementedError(
    "Insert the existing SVM inference code here."
)

# ============================================================
# END - INSERT EXISTING TF-IDF + SVM INFERENCE CODE HERE
# ============================================================
```

Adjust the comments and expected variable names based on the actual existing implementation.

I want to be able to paste my existing code into this section with minimal changes.

Do not rewrite the TF-IDF and SVM training methodology.

Do not create a new model.

Do not retrain the model.

Do not introduce new hyperparameter experiments.

Do not change the existing calibration methodology.

Preserve the exact confidence score and acceptance threshold methodology.

If the existing implementation uses the difference between the two highest calibrated prediction probabilities, preserve that approach.

If it uses another score, preserve that score.

Do not assume a threshold of 0.60 unless confirmed by the existing notebook.

Never interpret raw SVM decision scores as probabilities.

## Step 3 — Confidence-based routing

After SVM inference, separate the predictions into two DataFrames.

For example:

```python
df_svm_accepted = df_svm[
    df_svm["svm_accepted"]
].copy()

df_llm_pending = df_svm[
    ~df_svm["svm_accepted"]
].copy()
```

Use the actual existing acceptance methodology.

Ensure that missing or invalid confidence scores cannot be accepted automatically.

Display a simple routing summary containing:

- Total TEST samples.
- SVM accepted samples.
- SVM accepted coverage.
- LLM fallback samples.
- LLM fallback coverage.

Verify that:

- Both subsets are mutually exclusive.
- Both subsets together contain every original TEST record.
- There are no duplicate record identifiers.

## Step 4 — Save SVM accepted predictions

Immediately after routing, save:

svm_accepted.csv

This file must be generated before any LLM inference request is executed.

For the accepted records:

```python
df_svm_accepted["final_prediction"] = (
    df_svm_accepted["svm_prediction"]
)

df_svm_accepted["prediction_source"] = "SVM"
```

Keep the existing SVM prediction and confidence information available for analysis.

Do not send accepted transcriptions to the LLM.

If no records are accepted, generate an empty CSV with the expected column headers.

## Step 5 — Local PII masking

Apply exactly the same local preprocessing and PII masking methodology as the full LLM notebook.

Use R5.

Apply masking exclusively to the records routed to the LLM.

Replace detected PII with the approved placeholders.

Verify masking before allowing the records into the LLM inference workflow.

Do not send raw transcriptions.

## Step 6 — Select the token budget

Include a simple editable code cell:

```python
BATCH_TOKEN_BUDGET = 8192
```

I will manually enter the token budget selected in the full LLM notebook.

Do not run the batch size experiment again.

Do not introduce an automatic dependency on the full LLM notebook.

Do not load previous LLM predictions.

Do not implement caching or replay.

## Step 7 — LLM classification

Use exactly the same implementation as the full LLM notebook for:

- Japanese system prompt.
- Local PII masking.
- Masking validation.
- Token counting.
- Batch generation.
- Input serialization.
- Internal endpoint function.
- Fixed cURL parameters.
- Request execution.
- Output parsing.
- Output validation.
- Failure handling.
- Incremental saving.

Only process the transcriptions rejected by the SVM.

Generate a local workload preview before executing inference.

Execute the actual LLM inference in a separate code cell.

If there are no rejected records, execute zero LLM requests.

## Step 8 — Export LLM predictions

Save:

llm_fallback.csv

For successful LLM predictions:

```python
df_llm_fallback["final_prediction"] = (
    df_llm_fallback["llm_prediction"]
)

df_llm_fallback["prediction_source"] = "LLM"
```

Preserve the original SVM prediction and confidence information for these records when available.

This will allow subsequent analysis of whether the LLM corrected an SVM error.

If the LLM prediction fails, retain the row with an explicit failure or review status.

Do not silently replace an unsuccessful LLM prediction with the rejected SVM prediction.

## Step 9 — Combine both prediction sources

Load the two current prediction CSV files:

- svm_accepted.csv
- llm_fallback.csv

Preserve the correct data types, including leading zeros in intent IDs.

Combine the two DataFrames.

Conceptually:

```python
df_final = pd.concat(
    [
        df_svm_accepted,
        df_llm_fallback
    ],
    ignore_index=True
)
```

Validate the final DataFrame.

Ensure:

- Every original TEST record is present.
- There are no duplicate records.
- No record appears in both prediction sources.
- Accepted records use SVM predictions.
- Successfully routed records use LLM predictions.
- Failed records remain identifiable.
- The original record ordering is restored.

Do not use drop_duplicates() to hide an incorrect merge or concatenation.

Save:

hybrid_predictions.csv

Suggested columns:

- row_key
- split
- svm_prediction
- svm_score
- svm_accepted
- llm_prediction
- final_prediction
- prediction_source
- status
- batch_id
- truncated

## Step 10 — Hybrid routing summary

Generate a simple summary showing:

- Total TEST records.
- SVM accepted records.
- SVM coverage.
- SVM accepted accuracy.
- SVM selective risk.
- LLM fallback records.
- LLM coverage.
- Actual LLM accuracy on the fallback population.
- Overall hybrid accuracy.
- Failed LLM predictions.
- Number of original SVM errors corrected by the LLM.
- Number of originally correct SVM predictions incorrectly changed by the LLM.

Calculate these values using the actual aligned predictions and ground truth.

Do not assume a generic LLM accuracy.

Calculate the final overall accuracy directly from the complete combined predictions.

When both routes have valid predictions and matching denominators, verify the weighted accuracy calculation:

```text
Hybrid accuracy =
    (SVM coverage × SVM accepted accuracy)
    +
    (LLM coverage × LLM fallback accuracy)
```

Account explicitly for unresolved records when present.

Save:

routing_summary.csv

## Step 11 — Final evaluation

Execute exactly the same evaluation methodology as the other notebooks.

---

# 14. Common final evaluation methodology

This section must be implemented consistently in all three notebooks.

For R3, append this section exclusively at the end.

For the two new notebooks, include this section after final inference and prediction consolidation.

Use the same metric definitions, category grouping, report structure and chart style.

Keep the implementation simple and visible.

Evaluation and visualisation cells must never call the LLM.

I should be able to rerun these cells independently after predictions are available.

For the two new notebooks, allow the evaluation to be regenerated from previously saved prediction CSVs and locally joined ground-truth labels.

## 14.1 Overall classification summary

Generate a simple summary table containing:

- Total records.
- Records with valid ground truth.
- Records without valid ground truth.
- Valid predictions.
- Missing or failed predictions.
- Correct predictions.
- Incorrect predictions.
- Prediction coverage.
- Overall classification accuracy.
- Accuracy among valid predictions.
- Macro-F1.

For the LLM notebooks, also include an appropriate separate operational summary containing:

- Total LLM requests.
- Total input tokens.
- Total output tokens.
- Total tokens.
- Average tokens per processed transcription.
- Execution time.
- Failed requests.

Use the following definitions:

```text
N = Number of records with valid ground truth.

V = Number of labelled records with a valid prediction.

C = Number of correctly classified records.
```

```text
Prediction coverage = V / N

Overall accuracy = C / N

Accuracy among valid predictions = C / V
```

Include unsuccessful predictions in the overall accuracy denominator when valid ground truth is available.

This prevents a model from appearing more accurate simply because difficult records failed to produce predictions.

Handle zero denominators appropriately.

Do not include records without valid ground truth in supervised accuracy calculations.

If the labels originate from another model, clearly identify the results as agreement with those reference labels.

Distinguish human-verified labels when available.

Save:

summary.csv

## 14.2 TP, TN, FP and FN per intent category

This is a multiclass classification problem.

Calculate TP, TN, FP and FN for each intent category using a one-vs-rest interpretation.

For every category k:

```text
TP = Records where the actual category is k
     and the predicted category is k.

FN = Records where the actual category is k
     and the predicted category is different from k
     or no valid prediction is available.

FP = Records where the actual category is different from k
     and the predicted category is k.

TN = Records where the actual category is different from k
     and the predicted category is different from k.
```

These can be calculated as:

```text
TP = count(y_true == k AND y_pred == k)

FN = count(y_true == k AND y_pred != k)

FP = count(y_true != k AND y_pred == k)

TN = N - TP - FN - FP
```

Handle missing predictions explicitly so they are included correctly.

Calculate:

```text
Support = TP + FN

Precision = TP / (TP + FP)

Recall = TP / (TP + FN)

F1 = 2 × TP / (2 × TP + FP + FN)
```

Create an easy-to-read table containing:

| Column | Meaning |
|---|---|
| intent_id | Intent category |
| support | Actual number of records |
| predicted_count | Number of times the category was predicted |
| TP | True positives |
| TN | True negatives |
| FP | False positives |
| FN | False negatives |
| precision | Precision |
| recall | Recall |
| f1_score | F1 score |

Include all valid intent categories, including categories with no true samples in the evaluation population.

Preserve the original intent IDs.

Handle zero denominators appropriately.

Verify that for each category:

```text
TP + TN + FP + FN = N
```

Do not sum all true negatives across categories to produce a misleading global classification metric.

Calculate macro-F1 using a consistent set of supported ground-truth categories across the three notebooks.

Display a compact preview of the resulting DataFrame.

Save the complete table to:

per_intent.csv

## 14.3 Distribution of categories by number of samples

I want to understand whether the classification approach performs differently for intents with large amounts of data compared with intents that have very few samples.

Group intent categories based on the actual number of ground-truth samples belonging to each category in the evaluation population.

Use the following groups:

- 0 samples.
- 1–5 samples.
- 6–10 samples.
- 11–25 samples.
- 26–50 samples.
- 51–100 samples.
- 101+ samples.

Keep the boundaries visible and easy to modify in the code.

Use the same methodology for all notebooks.

Do not group categories according to the number of predicted samples.

For each category:

```text
Category support =
    Number of records actually belonging to that intent.
```

Assign each category to the appropriate support group.

Then calculate the following for every group:

- Number of intent categories.
- Total number of actual samples.
- Percentage of the complete evaluation dataset.
- Number of correct predictions.
- Number of incorrect predictions.
- Number of unresolved predictions.
- Classification accuracy.

The accuracy for each group should be calculated as:

```text
Group accuracy =
    Total correctly classified samples in the group
    /
    Total actual samples in the group
```

This is a sample-weighted classification accuracy.

Do not use a simple average of the individual category accuracies.

Do not include true negatives from unrelated categories in the accuracy calculation.

For an individual category, accuracy among samples genuinely belonging to that category corresponds to its recall.

For example, the resulting table should have a structure similar to:

| Support group | Categories | Total samples | Correct | Incorrect | Accuracy |
|---|---:|---:|---:|---:|---:|
| 0 | - | - | - | - | N/A |
| 1–5 | - | - | - | - | - |
| 6–10 | - | - | - | - | - |
| 11–25 | - | - | - | - | - |
| 26–50 | - | - | - | - | - |
| 51–100 | - | - | - | - | - |
| 101+ | - | - | - | - | - |

Use actual calculated results.

Do not invent example performance values.

Validate that:

- The sum of all sample counts equals the labelled evaluation population.
- The sum of all correctly classified records equals the overall correct prediction count.
- Every valid intent category belongs to exactly one support group.

Save:

by_support.csv

## 14.4 Distribution and accuracy bar charts

Generate a clean and easy-to-understand visualisation.

Use Matplotlib or Seaborn, depending on the libraries already available.

Create one figure containing two aligned bar charts.

### Chart 1 — Sample distribution

X-axis:

- 0
- 1–5
- 6–10
- 11–25
- 26–50
- 51–100
- 101+

Y-axis:

- Total number of samples belonging to the categories in each group.

Display the total sample count above each bar.

Where practical, also display the number of distinct intent categories in each group.

Suggested title:

"Distribution of Samples by Intent Category Size"

### Chart 2 — Classification accuracy

Use exactly the same X-axis categories and ordering.

Y-axis:

- Classification accuracy from 0% to 100%.

Display the accuracy percentage above each bar.

Suggested title:

"Classification Accuracy by Intent Category Size"

### Visualisation requirements

- Use the same visual style in all three notebooks.
- Keep the charts simple and readable.
- Use consistent category ordering.
- Include clear axis labels.
- Include meaningful chart titles.
- Use consistent colours.
- Avoid unnecessary decorations.
- Avoid overlapping annotations.
- Use readable font sizes.
- Preserve empty groups.
- Display N/A for groups where the accuracy is undefined.
- Include the evaluation split and sample size.
- Avoid misleading dual Y-axes.
- Use an available Japanese-compatible font where necessary.

Display the chart directly in the notebook.

Save the figure as:

support_accuracy.png

Use a sufficient resolution for inclusion in a business presentation.

---

# 15. Request monitoring and token accounting

For the two LLM notebooks, maintain a simple request-level DataFrame.

This should be separate from the transcription-level predictions.

Suggested columns:

- batch_id
- phase
- batch_token_budget
- batch_size
- input_tokens
- output_tokens
- total_tokens
- execution_time_sec
- valid_predictions
- invalid_predictions
- status
- usage_is_estimated

Use the phase column to distinguish:

- Pilot.
- Full LLM inference.
- Hybrid fallback inference.

Keep this implementation simple.

Do not implement an elaborate monitoring framework.

Save:

requests.csv

Make sure that tokens are counted once per API request.

Do not multiply the total tokens of a batch by the number of transcriptions in the batch.

If a batch contains 10 transcriptions and consumes 15,000 tokens, the total consumed tokens for that request are 15,000.

Calculate token consumption per transcription by dividing the total tokens by the number of processed transcriptions.

Account for the repeated system prompt in each request.

Use actual API usage information where available.

Clearly identify estimated token counts.

Do not invent monetary costs or assume provider pricing.

---

# 16. Validation and testing

Before delivering the implementation, perform small offline validation checks.

Do not execute real LLM API calls during development.

Do not use real customer transcriptions for synthetic testing.

Use a mock endpoint and small synthetic Japanese examples.

## 16.1 Existing notebook preservation

Verify that:

- R3 retains all its original cells.
- The original cells are in the same order.
- The original source code is unchanged.
- Existing outputs are unchanged.
- Existing metadata is unchanged.
- Only the final evaluation section was appended.
- R4 is completely unchanged.

## 16.2 Data consistency

Verify that:

- The original dataset preparation methodology is respected.
- TRAIN, VALIDATION and TEST assignments are preserved.
- The full LLM workflow only processes TEST.
- The batch experiment does not inspect ground-truth labels.
- The final TEST record identifiers match the original TEST population.
- No unexpected duplicate or missing records are introduced.

## 16.3 PII masking

Use synthetic Japanese examples containing representative sensitive information supported by R5.

Verify that:

- The appropriate placeholders replace detected PII.
- Original detected sensitive values are absent from the outgoing request.
- Japanese intent-bearing words remain available.
- Already masked placeholders remain understandable.
- Failed masking prevents the LLM request.
- Empty transcriptions are handled appropriately.
- Raw transcriptions cannot accidentally be passed to the LLM function.
- Both pilot and final inference paths use the same masking methodology.
- Hybrid fallback uses the same masking methodology.

## 16.4 Batch generation

Verify that:

- No eligible record is accidentally omitted.
- Normal batches respect the selected input budget.
- The endpoint context limit is respected.
- Transcriptions are preserved in full whenever possible.
- Oversized transcriptions are handled.
- Output token capacity is reserved.
- Changing the input token budget does not change the cURL generation parameters.
- Multiple requests completing out of order do not affect record alignment.

## 16.5 LLM response validation

Test:

- One transcription.
- Multiple transcriptions.
- Repeated intent IDs.
- Intent IDs containing leading zeros.
- Invalid JSON.
- Missing predictions.
- Additional predictions.
- Invalid categories.
- Empty responses.
- Truncated responses.
- Request failures.

Ensure that invalid responses are never silently aligned with the wrong records.

## 16.6 Hybrid routing

Test:

- All records accepted by the SVM.
- All records rejected by the SVM.
- A mixture of both routes.
- Empty accepted DataFrame.
- Empty fallback DataFrame.
- Failed LLM predictions.

Verify that:

- Accepted records never reach the LLM.
- The accepted CSV is written before the first LLM request.
- The combined dataset contains exactly one row per original record.

## 16.7 Evaluation metrics

Use the following small offline fixture to validate the metric calculations.

```text
Actual:      A  A  B  B  C
Predicted:   A  B  B  -  A
```

The dash represents an unresolved prediction recorded internally by Python.

Expected results:

```text
Total labelled samples = 5
Valid predictions = 4
Correct predictions = 2

Prediction coverage = 80%
Overall accuracy = 40%
Accuracy among valid predictions = 50%
```

For category A:

```text
TP = 1
TN = 2
FP = 1
FN = 1
```

The support group 1–5 should contain:

```text
Number of categories = 3
Total samples = 5
Correct predictions = 2
Accuracy = 40%
```

Also verify the behaviour when a record lacks ground truth.

## 16.8 Output management

Verify that:

- Results are written progressively.
- Reusing the same RUN_ID overwrites the corresponding stage results.
- Changing RUN_ID preserves previous results.
- Different notebooks do not overwrite each other.
- Evaluation cells can execute without generating LLM requests.
- Rerunning an inference cell generates fresh requests.
- No prediction caching or replay has been introduced.

Keep all these verification checks outside the normal notebook reading flow whenever possible.

Do not create large testing sections inside the notebooks.

---

# 17. Execution and cost constraints

This project involves paid LLM inference and potentially sensitive customer data.

During implementation:

- Do not execute the provided cURL command.
- Do not execute real LLM inference.
- Do not run the complete dataset.
- Do not retrain the existing SVM.
- Do not download additional models.
- Do not call external PII services.
- Do not send customer data outside the approved internal environment.
- Do not create unnecessary API calls.
- Do not use an LLM judge.
- Do not create multiple additional experiments.
- Do not automatically execute retries.
- Do not implement caching or replay.

I will manually execute the notebooks after reviewing the implementation.

Clearly identify cells that generate paid API requests.

Include a brief warning explaining that running all cells in either new notebook may generate paid inference requests.

Keep all expensive operations isolated from:

- Imports.
- Data loading.
- Local masking.
- Token analysis.
- Batch planning.
- Evaluation.
- Visualisation.

---

# 18. Final implementation priorities

Use the following priorities when deciding between different implementation approaches.

1. Correctness of the original classification methodology.
2. Protection of sensitive customer information.
3. Dataset consistency and evaluation integrity.
4. Preservation of the existing SVM notebook.
5. Readability and simplicity.
6. Ease of manual experimentation.
7. Low token consumption.
8. Low number of API requests.
9. Computational efficiency.

Do not sacrifice classification correctness or privacy for token savings.

Do not introduce unnecessary abstractions to improve theoretical scalability.

The current objective is to build a clean, understandable and reliable experimental implementation.

I want to be able to open each notebook, understand the complete pipeline, execute each step individually, inspect the intermediate results and modify individual operations without having to understand an external framework.

---

# 19. Final handoff

After completing the implementation, provide:

1. The existing SVM notebook with only the final evaluation section appended.
2. The new 01_Full_LLM.ipynb notebook.
3. The new 02_Hybrid_SVM_LLM.ipynb notebook.
4. A short summary of the implementation.
5. The exact location of the SVM placeholder.
6. The exact location of the LLM calling function.
7. The exact location of the batch experiment cell.
8. The exact location of the final token budget setting.
9. The output directory structure.
10. Any unresolved references or assumptions.
11. A summary of offline verification performed.

Clearly distinguish what was tested locally from what still requires execution using my internal endpoint.

Do not fabricate classification performance, token consumption, execution times or cost savings.

If any implementation detail is missing from the provided references, use the existing surrounding project context where possible.

If a genuinely required dependency cannot be determined, isolate that specific dependency and clearly explain what is missing.

Complete all remaining independent work.

Keep the final chat response concise.

Do not reproduce the entire contents of the notebooks in the chat if the files have already been created successfully.