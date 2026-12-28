Azure PII detection for Japanese STT intent classification

Your colleague’s snippet is the main component you need. Azure AI Language has a pretrained NLP model specifically designed to identify personally identifiable information (PII).

You can use it directly without training a model, downloading weights from Hugging Face, implementing hundreds of regex rules or using an LLM.

This walkthrough shows how to replicate it in a Synapse notebook or local Python environment.

> **Privacy boundary.** Both live options send text to Azure. Use synthetic examples until you have an endpoint, region, identity and environment approved for your customer transcripts. Keep raw transcripts, entity values and unreviewed outputs inside your restricted environment.

1. What is Azure AI Language PII detection?

Azure AI Language is a managed NLP service provided by Microsoft. One of its capabilities is Personally Identifiable Information Detection, which performs a specialized form of Named Entity Recognition (NER).

You provide a text, and Azure identifies which parts of that text contain personal information.

Consider this synthetic transcript.

山田太郎です。電話番号は090-1234-5678です。
メールアドレスを変更したいです。

Azure could identify the following entities.

|Text         |Category   |Confidence|
|-------------|-----------|---------:|
|山田太郎         |Person     |0.99      |
|090-1234-5678|PhoneNumber|0.98      |

The confidence scores are illustrative.

The advantage over regex is that Azure can use linguistic context to recognize entities such as people’s names and addresses, even when they don’t follow a fixed format.

Microsoft lists Japanese as a supported language.

flowchart TD
    A[STT transcript] --> B[Azure AI Language]
    B --> C[Pretrained PII detection model]
    C --> D[Detected entities]
    C --> E[Automatically redacted text]
    D --> F[Custom placeholders]
    E --> G[Privacy validation]
    F --> G
    G --> H[Intent classification]

2. What do you need to use it?

|Requirement            |Description                          |
|-----------------------|-------------------------------------|
|Azure Language resource|The deployed Azure service           |
|Endpoint               |URL to access that service           |
|Credential             |Permission to authenticate against it|

Since your colleague is already using it, you can ask them the following.

> Could you share the Azure Language endpoint you’re using for PII detection and how you’re initializing the credential? Are you using Managed Identity or retrieving the API key from Key Vault?

You may already have the infrastructure available. Ask for the authentication method and approved resource details. Keep secret values out of messages and notebook source code.

3. Step-by-step implementation

Start by creating these cells in a new notebook.

Cell 1 — Install dependencies

%pip install azure-ai-textanalytics==5.4.0 azure-identity

The first library contains the Azure NLP client. The second handles Azure authentication.

This walkthrough uses version 5.4.0 because it corresponds to the SDK interface your colleague shared. See the Azure Text Analytics Python SDK documentation.

If your Synapse Spark pool already has these libraries installed, skip this step. For a local terminal, use python -m pip install azure-ai-textanalytics==5.4.0 azure-identity.

Cell 2 — Connect to Azure

If your colleague already has language_endpoint and credential defined, simply reuse them.

from azure.ai.textanalytics import TextAnalyticsClient

client = TextAnalyticsClient(
    endpoint=language_endpoint,
    credential=credential
)

Otherwise, choose one of the two options below.

Option A — Azure identity

from azure.identity import DefaultAzureCredential
from azure.ai.textanalytics import TextAnalyticsClient

language_endpoint = (
    "https://YOUR-RESOURCE.cognitiveservices.azure.com/"
)

credential = DefaultAzureCredential()

client = TextAnalyticsClient(
    endpoint=language_endpoint,
    credential=credential
)

This works when your environment has a supported Azure identity configured with the necessary permissions. Use the custom subdomain for your resource.

Option B — Synapse with Key Vault

If your team stores credentials in Key Vault, use the linked service.

from notebookutils import mssparkutils
from azure.core.credentials import AzureKeyCredential
from azure.ai.textanalytics import TextAnalyticsClient

language_endpoint = (
    "https://YOUR-RESOURCE.cognitiveservices.azure.com/"
)

api_key = mssparkutils.credentials.getSecret(
    "KEY_VAULT_NAME",
    "SECRET_NAME",
    "LINKED_SERVICE_NAME"
)

credential = AzureKeyCredential(api_key)

client = TextAnalyticsClient(
    endpoint=language_endpoint,
    credential=credential
)

Synapse supports retrieving secrets through linked Key Vault services.

Both options use the same PII detection service.

Cell 3 — Create some testing data

Before using your actual STT data, create a few synthetic Japanese transcripts.

batch = [
    "私の名前は山田太郎です。住所を変更したいです。",
    "電話番号は090-1234-5678です。",
    "メールアドレスはtaro@example.comです。",
    "東京都新宿区西新宿に住んでいます。",
    "保険を解約したいです。"
]

Each element of the list represents one document. In your case, that would normally be one call transcript or a section of a long call.

Cell 4 — Execute PII detection

This is your colleague’s snippet with the response assigned to a variable.

results = client.recognize_pii_entities(
    documents=batch,
    language="ja",
    disable_service_logs=True
)

This single function performs the Azure PII detection.

|Parameter                  |Meaning                                                   |
|---------------------------|----------------------------------------------------------|
|`documents`                |List of texts to analyze                                  |
|`language="ja"`            |Analyze Japanese text                                     |
|`disable_service_logs=True`|Disable service-side troubleshooting logging of input text|

There are other optional parameters, but I would leave them at their defaults initially. Avoid restricting the categories because you want broad detection coverage. Disabling service logging does not control your own notebook outputs or HTTP traces.

See the Python method reference.

4. Understanding what Azure returns

The variable results contains one result for each document you submitted.

Each successful result has two particularly useful attributes.

result.entities
result.redacted_text

The following loops show how to access both attributes.

Option 1 — See what Azure detected

Run this only on synthetic examples. The entity text contains the original personal information.

import pandas as pd

rows = []

for i, result in enumerate(results):
    if result.is_error:
        continue

    for entity in result.entities:
        rows.append({
            "document": i,
            "text": entity.text,
            "category": entity.category,
            "confidence": entity.confidence_score,
            "offset": entity.offset,
            "length": entity.length
        })

entities_df = pd.DataFrame(rows)
display(entities_df)

You should get something conceptually similar to this.

|document|text            |category   |confidence|offset|length|
|-------:|----------------|-----------|---------:|-----:|-----:|
|0       |山田太郎            |Person     |0.99      |5     |4     |
|1       |090-1234-5678   |PhoneNumber|0.98      |5     |13    |
|2       |taro@example.com|Email      |0.99      |8     |16    |

These are illustrative results. The actual detections and scores will come from your Azure resource.

What does each attribute mean?

|Attribute                |Explanation                                                   |
|-------------------------|--------------------------------------------------------------|
|`entity.text`            |Original sensitive information                                |
|`entity.category`        |Type of sensitive information                                 |
|`entity.confidence_score`|Model confidence in the detection                             |
|`entity.offset`          |Character position where the entity starts, counting from zero|
|`entity.length`          |Number of characters occupied by the entity                   |
|`entity.subcategory`     |Additional classification, when available                     |

Microsoft exposes these attributes through the PiiEntity object. Python uses Unicode code-point indexing by default, which is useful when replacing Japanese text.

Option 2 — Get automatically masked text

Azure already does this for you. Use the synthetic examples for this display too, since a missed entity can remain in the output.

for result in results:
    if not result.is_error:
        print(result.redacted_text)

Illustrative output follows.

私の名前は****です。住所を変更したいです。
電話番号は*************です。
メールアドレスは****************です。
*********に住んでいます。
保険を解約したいです。

You have now implemented NLP-based PII masking without writing a single regex.

5. How to replace PII with placeholders

This is the approach I would use for your intent classification model.

Azure has identified where every detected entity is located. You only need to decide what to replace it with.

Cell 5 — Define your replacement strategy

PLACEHOLDERS = {
    "Person": "",
    "Address": "[ADDRESS]",
    "PhoneNumber": "[PHONE]",
    "Email": "[EMAIL]",
    "CreditCardNumber": "[CARD]",
    "JPBankAccountNumber": "[ACCOUNT]",
    "JPMyNumberPersonal": "",
    "DateTime": "",
    "Age": "",
    "IPAddress": "",
}

Any detected category outside this dictionary will also be removed.

Cell 6 — Implement the replacement function

def replace_pii(text, result):
    if result.is_error or result.warnings:
        return None

    entities = sorted(
        result.entities,
        key=lambda entity: entity.offset,
        reverse=True
    )

    masked_text = text
    previous_start = len(text)

    for entity in entities:
        start = entity.offset
        end = start + entity.length

        # Withhold unexpected or overlapping spans
        if not (0 <= start < end <= previous_start):
            return None

        if text[start:end] != entity.text:
            return None

        replacement = PLACEHOLDERS.get(
            entity.category, ""
        )

        masked_text = (
            masked_text[:start]
            + " " + replacement + " "
            + masked_text[end:]
        )

        previous_start = start

    return " ".join(masked_text.split())

Why do we use reverse=True?

Imagine this sentence.

My name is Carlos and my email is carlos@example.com

Azure identifies two entities in this example.

|Entity            |Start|Length|
|------------------|----:|-----:|
|Carlos            |11   |6     |
|carlos@example.com|34   |18    |

If you remove Carlos first, the position of the email changes. By starting with the last entity, you preserve the original locations of all preceding entities.

Cell 7 — Apply the function

masked_texts = [
    replace_pii(text, result)
    for text, result in zip(batch, results)
]

For your synthetic examples, you can compare the results.

comparison_df = pd.DataFrame({
    "original": batch,
    "masked": masked_texts
})

display(comparison_df)

The following table shows an illustrative result.

|Original                   |Masked              |
|---------------------------|--------------------|
|私の名前は山田太郎です。住所を変更したいです。    |私の名前は です。住所を変更したいです。|
|電話番号は090-1234-5678です。      |電話番号は [PHONE] です。   |
|メールアドレスはtaro@example.comです。|メールアドレスは [EMAIL] です。|
|東京都新宿区西新宿に住んでいます。          |[ADDRESS] に住んでいます。  |
|保険を解約したいです。                |保険を解約したいです。         |

The intent remains available for your TF-IDF model.

6. How to apply it to your actual dataset

Azure has a limit of five documents per synchronous PII request and 5,120 text elements per document. See Azure Language service limits.

Therefore, you need to process your data in batches.

Cell 8 — Batch processing

def mask_transcripts(texts, client):
    batch_size = 5
    masked_texts = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        output = [None] * len(batch)

        valid = [
            (j, text)
            for j, text in enumerate(batch)
            if isinstance(text, str)
            and text.strip()
            and len(text) <= 5120
        ]

        if not valid:
            masked_texts.extend(output)
            continue

        try:
            results = client.recognize_pii_entities(
                documents=[text for _, text in valid],
                language="ja",
                disable_service_logs=True
            )

            if len(results) != len(valid):
                raise ValueError("Incomplete response")

            for (j, text), result in zip(valid, results):
                output[j] = replace_pii(text, result)

        except Exception:
            output = [None] * len(batch)

        masked_texts.extend(output)

    return masked_texts

This simplified implementation withholds oversized documents and failed requests. It uses Python’s len as a conservative size check. For full-length STT transcripts, use the overlapping chunk implementation in the previously prepared STT-Intent-Masking.ipynb notebook.

> A `None` result means the transcript was withheld. A successful response with zero detections can retain the entire original text. Treat all returned text as a candidate for review.

With pandas

This example assumes your transcript column is called Transcript.

texts = df["Transcript"].tolist()

masked_df = pd.DataFrame({
    "masked_transcript": mask_transcripts(
        texts,
        client
    )
})

With Synapse Spark

For your first experiment, process 100 calls.

sample_df = (
    df.select("Transcript")
      .limit(100)
      .toPandas()
)

masked_texts = mask_transcripts(
    sample_df["Transcript"].tolist(),
    client
)

masked_df = spark.createDataFrame(
    [(text,) for text in masked_texts],
    schema="masked_transcript string"
)

You now have a Spark DataFrame containing only the candidate masked transcripts.

For production processing, avoid converting your entire dataset to pandas or calling Azure independently from every Spark row.

7. How to analyze Azure’s performance

Before implementing additional regex, first understand what Azure is already detecting in your Japanese STT data.

You can aggregate the detected categories without storing the sensitive values. The following code summarizes the results variable from Cell 4. For counts across the entire dataset, update the counter inside the batch loop as each response arrives.

from collections import Counter

category_counts = Counter()

for result in results:
    if result.is_error:
        continue

    for entity in result.entities:
        category_counts[entity.category] += 1

summary = pd.DataFrame(
    category_counts.most_common(),
    columns=["category", "detections"]
)

display(summary)

A larger dataset might produce the following illustrative output.

|Category           |Detections|
|-------------------|---------:|
|Person             |183       |
|PhoneNumber        |96        |
|Address            |72        |
|DateTime           |65        |
|Email              |23        |
|JPBankAccountNumber|12        |

This tells you what Azure is finding. You’ll still need to manually review a representative sample inside your restricted environment to determine what it is missing.

Pay particular attention to the following cases.

• Japanese names transcribed in hiragana or katakana.
• Numbers spoken digit by digit.
• Insurance policy numbers.
• Internal customer identifiers.
• Medical diagnoses and medical histories.
• Authentication information distributed across multiple speaker turns.

These are the areas where additional rules might be necessary.

8. What I would implement in your project

I would start with three components.

|Component            |Technology                       |Responsibility                                            |
|---------------------|---------------------------------|----------------------------------------------------------|
|PII detection        |Azure AI Language                |Identify personal information using NLP                   |
|Replacement          |Python                           |Replace detected entities with placeholders or remove them|
|Additional protection|Targeted regex and business rules|Address verified detection gaps and SPII                  |

There is no need to write a large regex-based masking system upfront.

Let Azure do the detection first. Analyze its false negatives and introduce custom rules where necessary.

Avoid filtering detections by confidence initially. Even a low-confidence detection could contain real personal information. For this use case, accidentally removing a little irrelevant text is generally preferable to leaking customer information.

Azure PII detection cannot guarantee complete removal of sensitive personally identifiable information (SPII), particularly medical narratives. Until you’ve validated its performance, keep the resulting transcripts within your approved corporate environment.

Official Microsoft documentation

• Azure PII detection overview
• Supported PII entity categories
• TextAnalyticsClient Python documentation
• Azure Language API limits

Recommended first step. Get the endpoint and approved credential setup from your colleague, run Cells 1–4 with synthetic Japanese transcripts, and inspect the detected entities. Once you understand exactly what Azure returns, implementing the placeholder strategy becomes straightforward.