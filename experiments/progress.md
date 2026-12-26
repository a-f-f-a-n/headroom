# Research progress

## M13 • Measurement repair
- [Contract and evidence](../docs/validation.md), [replay inventory](legacy_audit.csv). Historical termination cannot be recovered. Preserved all prior files.
- Fixed answer boundary, timestamp, scheduling and deadline logic. CPU tests exercise synthetic chunks and trace joins. GPU clock ordering and actual tokenizer need a live pilot. Zero CU spent.
- Local Python 3.12 editable install, Ruff and 72 tests passed. Remote workflow remains unverified.
- Next hypothesis: KV pressure changes the load at which deadline goodput falls. Compare paired traces before changing policies.
