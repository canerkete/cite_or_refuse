# Data Retention and Deletion

## Customer data

Customer records are retained for the life of the contract plus 24 months, after
which they are deleted permanently from primary storage and from backups on the
next backup rotation.

Customers may request early deletion at any time. We complete verified deletion
requests within 30 days of receiving them, and confirm in writing once done.

## Backups

Database backups run nightly and are retained for 90 days. Backups are encrypted
at rest and stored in a separate region from production.

We perform a full restore test once per quarter against a staging environment.
A backup that has never been restored is not a backup.

## Application logs

Application logs are retained for 30 days. Logs must never contain customer
personal data, payment details or authentication tokens; the logging library
redacts known sensitive fields before write.

## Audit trail

Security audit events — logins, permission changes, data exports — are retained
for 7 years and are stored append-only. Audit records cannot be edited or
deleted by anyone, including administrators.

## Employee records

Employee records are held for 6 years after the end of employment, as required
for tax and employment purposes, then destroyed.
