# What can be joined across the public coda tables?

Checked 27 November 2026. This is a table-to-table audit. The numbered DSWP WAVs have no documented coda key in their dataset card.

| Pinned source | Table | What we checked |
|---|---|---|
| [Sharma et al.](https://github.com/pratyushasharma/sw-combinatoriality/tree/7228c8eed2cc27ddd23b74c51aeccec9d762389e/data) | DominicaCodas.csv | 8,719 unique codaNUM2018 values. Includes duration, ICI, type, clan, unit and date. SHA-256 53dd44fbfb0040da93656aa44883954f3abe18dd6539e90c625af86a96db6b45 |
| Same revision | sperm-whale-dialogues.csv | 3,840 rows with REC, Whale, TsTo, Duration and ICIs. It contains neither codaNUM2018 nor a DSWP WAV filename. SHA-256 1856c8bf915cc5ae6f928aaa2036cbbc6ad8840bb6e4f6a96aaeb96953215da2 |
| [CETI vowel study](https://github.com/Project-CETI/coda-vowel-phonology/tree/be751b8761c87813754dba10ad7068a9e71367c0) | codamd.csv | 1,375 unique codanum values. Contains focal status, whale, codatype, Duration and the human vowel assignment handv. SHA-256 e3fc6b402eeafa94a168ed215255255ed3d3acbeef2d65abe54312526b42a899 |

**Finding.** Every vowel-table coda ID occurs exactly once in the larger Dominica table. Each pair's duration agrees within 0.00046 seconds. Coda types agree for 1,363 pairs and disagree for 12. Preserve both authors' labels and the disagreement flags. Agreement of ID and independently checked duration supports the crosswalk; dataset authors have not confirmed it to us. The exchange table requires a separate key or timing verification.

The vowel authors distinguish hand annotation (handv), automated calls (autovbycoda), and an undetermined human call (empty handv). The focal-coarticulation table gives consecutive coda IDs, identities and times. Its audio-array indices reference processing structures omitted from the public dataset. [Authors' field definitions](https://github.com/Project-CETI/coda-vowel-phonology/blob/be751b8761c87813754dba10ad7068a9e71367c0/README.9t6qu.md)

Reproduce the audit locally with these exact CSV revisions:

```bash
python3 audit_coda_tables.py DominicaCodas.csv codamd.csv new_audit.csv
```

The [machine-readable audit](assets/mapping/coda_table_audit.csv) records key presence, duration difference and type agreement. No inferred mapping to our pilot audio is included. For a future community release, establish permissions for each source table, attribution, permitted derivatives and redistribution separately from code or article licenses. Keep original files at their upstream locations and review the rights for the proposed crosswalk itself. No external release was made.
