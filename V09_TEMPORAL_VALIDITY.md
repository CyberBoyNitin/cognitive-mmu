# v0.9 Temporal Validity

Default TTLs (hours): stable facts 8760, user preferences 2160, project config
720, technical docs 336, external info 24, temporary observations 2. Override
per memory via `temporal_validity.ttl_hours` or `valid_until`.

`last_verified_timestamp` is the freshness reference; original creation time is
preserved. `is_expired` and `due_for_reverification` are separate checks. The
revalidation scheduler prioritizes expired, high-usage, important and conflicted
memories and runs at most `CMMU_MAX_VERIFICATIONS_PER_BATCH` per pass.

Historical memories are preserved when marked outdated; they are not deleted.
