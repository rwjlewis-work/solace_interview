# Demonstration Data Quality Exception Handling

Document ID: DEMO-DQ-002
Status: Fictional demonstration policy. Not a DHA directive.

## Exception categories
Missing required fields, unsupported resource types, invalid subject references, invalid calendar dates, and incomplete coded values are data-quality exceptions. The workflow records each finding with a stable error code and field path.

## Correction and resubmission
Do not silently repair, infer, or accept an invalid submission. Return the findings to the submitting partner for correction and resubmission. A human reviewer may reject a submission, but cannot override deterministic validation failures in this demonstration.

## Evidence presented to reviewers
The review packet should show the original validation findings, relevant policy passages, source filenames, and stable citation identifiers. Policy text is advisory context for the reviewer; it does not replace the validator or an authoritative partner interface specification.
