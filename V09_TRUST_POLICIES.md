# v0.9 Trust Policies

States: `VERIFIED`, `PARTIALLY_VERIFIED`, `UNVERIFIED`, `OUTDATED`,
`CONFLICTED`, `QUARANTINED`, `REJECTED`.

Legal transitions include `UNVERIFIED → VERIFIED`,
`VERIFIED → OUTDATED|CONFLICTED|QUARANTINED`,
`CONFLICTED → VERIFIED|QUARANTINED|REJECTED`, and
`QUARANTINED → VERIFIED|PARTIALLY_VERIFIED|REJECTED`. Rejected is terminal.
Illegal transitions are logged and denied.

Retrieval policies:
- `strict` — only `VERIFIED`;
- `balanced` — `VERIFIED` + `PARTIALLY_VERIFIED` with status labels;
- `exploratory` — additionally allows unverified/outdated/conflicted, clearly labelled.

Quarantined/rejected memories never appear in normal retrieval.
