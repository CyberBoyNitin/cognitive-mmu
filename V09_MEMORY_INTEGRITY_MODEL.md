# v0.9 Memory Integrity Model

Each integrity memory records: `memory_id`, `source_id`, `source_agent_id`,
`content_preview`, `creation_timestamp`, `last_verified_timestamp`,
`evidence_refs`, `confidence`, `verification_status`, `temporal_validity`,
`provenance`, `version`, `integrity_score`, and namespace.

Dimensions are kept separate:
- **evidence quality** — trust level and validity of supporting records;
- **confidence** — declared confidence, not objective truth;
- **freshness** — temporal validity engine result;
- **relevance** — retrieval score from the query;
- **integrity score** — verification strategy outcome.

Missing evidence yields `UNVERIFIED`; no support is invented. All transitions
are stored with reason, actor, policy version and timestamp.
