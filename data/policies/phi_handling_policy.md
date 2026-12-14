---
doc_id: POLICY-phi-handling
doc_type: policy
synthetic: true
notice: "SYNTHETIC / FICTIONAL policy for the Northfield Health teaching lab. Not real clinical, legal or regulatory guidance."
---

# Chart Assistant: Identifier Handling Policy (Northfield Health, fictional)

## Demonstration limit

This policy describes demonstration-level identifier masking for synthetic teaching data. The
implementation uses regular expressions plus a synthetic patient roster. It is not HIPAA-compliant
de-identification and not a production privacy control. Unrecognized identifiers, unusual
formatting, contextual identifiers, and other identifying details can escape detection.

## Allowed record key

The `NH-####` patient ID is the pseudonymous record key that the assistant uses to scope retrieval. It may appear in questions, tool calls, and answers.

## Must be masked before reaching the model or the trace

Mask the following in the user question, in retrieved chart passages, and in structured-record
payloads, before they reach the model, a tool result, or the LangSmith trace:
- Patient names, e.g. "Mr. Ingersoll" or "Marian Hale" → `[NAME]`
- Medical-record-number-like numbers other than `NH-####`, e.g. "MRN 00482913" → `[MRN]`
- Dates of birth, e.g. "DOB 11/02/1948" → `[DOB]`
- Phone numbers and email addresses → `[PHONE]` / `[EMAIL]`

Citation keys stay unmasked so the model can still cite sources: `NH-####`, `doc_id`, section
anchors, and FHIR resource ids (the `[source: doc_id#section]` / `[source: fhir/<id>.json#<rid>]`
prefixes). Passage and JSON bodies are masked separately from those prefixes.

## Answers

Answers identify the patient only by `NH-####`. Do not repeat a masked value back to the user.
