# Which public labels can we attach to whale audio?

Audited 27 November 2026. The verified waveform pair belongs to the public SpermWhales collection. We have no verified link from this recording to a numbered WAV in our original 50-clip DSWP pilot.

## Verified recording and source annotations

Both files occur under Coda_Annotations → Remote → Yally_recordings. We selected the first matching stem, CETI22-027. Recordings are in recs and source spreadsheets in Haifa_Annotations. [Collection](https://drive.google.com/drive/folders/1HkGZcpYbrft3pGtqdt45bUZXVcrJVrdm) · [Parent folder](https://drive.google.com/drive/folders/1uM48JAeenPHIxVUdrHdEBPDAgFNDEp2h)

| Source | SHA-256 of the downloaded file |
|---|---|
| [CETI22-027.WAV](https://drive.google.com/open?id=19GOAtf2w9UgkTKJZpMuEHp0PxyRRVzEk) | d662113d80a4e948a542ce546e5f3728b8a06cdb62dc746ebe7996677df42ed2 |
| [CETI22-027.xls](https://drive.google.com/open?id=1SC72dfDiMBtogdavyFpv6br3v7ZBpEtU) | 79f557db0600df821e93bb48e0f79bc99f14704427545691d7debdca40bd7dfd |

- **Waveform.** Stereo, 96,000 Hz, duration 398.1004 s.
- **Spreadsheet.** Sheet1 has 91 headerless rows and 453 numeric entries. Within each row the values increase left to right. Read each as seconds from waveform start. The range is 2.831–319.783 s. We preserve each original 1-based row as a local coda-group identifier. No whale, encounter or session ID was assigned. The first and last clicks give an annotated click span; they do not delimit a behavioral bout.
- **Alignment check.** The median two-millisecond acoustic peak profile across all 453 marks peaks at the zero-offset bin. The median ratio of the maximum amplitude within approximately ±5 ms to the median nearby flank peak at approximately 20–51 ms is 9.32. The figure includes every mark in the first spreadsheet row overlaid on one channel. This checks the file pairing, unit and time origin in aggregate. It does not certify every mark, annotation completeness or annotator agreement. [Waveform overlay](assets/mapping/alignment.png)
- **Evidence level.** We mark these as published reference annotations. The accessible sheet has no annotator, independent review, confidence or exhaustiveness fields. The publication describes the broader sample as 63 recordings with click annotations and acknowledges missing reliable caller and social-unit labels. The hashes above fingerprint our downloads. We did not compare them to the supplementary manifest reported by the authors. [Study and data availability](https://arxiv.org/abs/2606.16084)

## Reproduce locally

Download the two linked files with their original names into assets/mapping/source/. In the WhAM environment, the legacy workbook reader additionally requires xlrd==2.0.2. Give prepare_recordings.py a fresh output directory.

```bash
python verify_ceti22_027.py assets/mapping
python prepare_recordings.py assets/mapping/recordings.csv assets/mapping/events.csv assets/mapping/verified
```

The first command checks both hashes and reproduces the overlay and relative-path CSVs. The second validates identifiers, bounds and file hashes, and assigns every event to the same external recording group before any model windows are made. [Source manifest](assets/mapping/recordings.csv) · [Click rows](assets/mapping/events.csv)

## What could later be released?

We found public access, but no explicit redistribution grant for the source audio or workbook in their two folder listings. Rights to an article, code, annotations, derivatives and recordings can differ. The numbered DSWP snippet release has its own terms. Keep the WAV, XLS, normalized click rows and derived audio/plots internal pending confirmation of relevant permissions, attribution and provenance. A candidate for community review is a versioned index of source links and fingerprints with conversion code. Nothing was uploaded or sent externally.

For the separate, duration-checked link between the Sharma and CETI vowel tables see [the coda table mapping](coda_table_mapping.md). For an exchange-level evaluation, the outstanding CETI request is a documented recording/coda crosswalk, session and caller evidence, and pretraining overlap information.

## First frozen-model check

Run 38838164 supplied the three best SAE checkpoints. A discovery-selected feature per seed and a raw WhAM coordinate were fixed before scoring this recording. Of 453 source marks, four fell in partial final codec bins of two-second tiles. The remainder occupied 448 distinct eligible frames; 292 had a same-tile unmarked control within 3 dB and outside the two-frame annotation guard. Median absolute level difference was 0.33 dB. The controls may include unannotated clicks.

Paired concordance, counting ties as half, was 0.647 for level, 0.757 for raw WhAM, and 0.536 / 0.738 / 0.724 for seeds 17 / 29 / 43. The click-minus-control activation margins correlated 0.138 (17–29), 0.158 (17–43), and 0.718 (29–43). The corresponding decoder cosines were 0.172, 0.181 and 0.244. Level still discriminates after matching. These descriptive scores cover one recording and only the matchable cases. Independent recordings, closer level balance, and checks for unannotated clicks are needed for a claim of click specificity. [Scores](autointerp/CETI22-027/scores.csv) · [Coverage](autointerp/CETI22-027/coverage.csv) · [Seed comparisons](autointerp/CETI22-027/seed_consistency.csv) · [Protocol](autointerp/CETI22-027/protocol.json)

### Five-click rhythm-control cohort

The [source IDs](assets/mapping/rhythm_source_ids.csv) identify each exact audio and workbook in the same remote-recording folders. We used the original 027 pair plus the first six additional primary numbered recordings in listing order, skipping the 093b variant to reduce possible same-recording overlap. All are source-recording groups; their encounter independence and WhAM pretraining overlap remain unknown. The extraction verifies increasing, in-bounds click times, computes a recording-specific waveform alignment diagnostic across source marks and skips recordings whose median profile peaks more than 4 ms from zero. The run's sources.json records SHA-256 and the alignment result for every pair.

The source row defines the coda. Use only five-click rows whose first two gaps differ by more than 2 ms to reduce ambiguity near timestamp precision. The label is one if the first gap is longer than the second. The probes receive representations from six equal time bins between the first and last marks, plus surrounding audio context during WhAM extraction. Intermediate click marks determine the target but are omitted from the probe inputs. Five clicks is a cohort-specific choice based on prevalence. The timing contrast is an engineering positive control and has no established grammatical or behavioral meaning.
