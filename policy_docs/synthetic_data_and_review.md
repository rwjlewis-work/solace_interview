# Synthetic Data and Reviewer Handling

Document ID: DEMO-SEC-003
Status: Fictional demonstration policy. Not a DHA directive.

## Synthetic data only
Use synthetic demonstration partner and patient records only. Do not submit real patient information or protected health information. The demonstration does not authorize clinical use or production exchange.

## Minimum necessary review
Limit reviewer attention to fields and passages needed to resolve the onboarding exception. Record an explicit reviewer identifier, decision, and comment. The local demonstration stores workflow state in a SQLite checkpoint database; protect that file as application data and do not commit it to source control.
