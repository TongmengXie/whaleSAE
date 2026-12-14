# Frozen first WhAM pilot

Use the 50 inspection clips, unpooled WhAM coarse layer 10, and independently initialized seeds 17, 29 and 43. A 2,560-feature dictionary expands the measured 1,280-dimensional input twofold. ReLU followed by per-frame TopK(32) caps activity at 1.25%. CETI’s coda-level rhythm and tempo findings motivate later timing probes. They do not estimate per-frame sparsity. Other k values are deferred.

Use a train-only global centered RMS scale and initialize a learnable shared encoder/decoder centering bias at the scaled training mean. This lets the model encode deviations from an average frame. Unit-norm decoder rows initially equal the encoder weights and train separately. Optimize frame MSE with Adam (0.0003, betas 0.9/0.999, epsilon 1e-8, zero weight decay), batch size 256, 50 epochs. Each run uses shuffle seed 101 and keeps the lowest validation MSE averaged equally over clips.

Freeze groups before fitting. Drop byte-identical repeats and group transitive waveform matches using absolute normalized cross-correlation >=0.90 over shifts with at least 80% overlap of the longer waveform (8 kHz mono for matching only). Split groups 60/20/20 with seed 19. This screen can miss echoes, excerpts and recordings from the same session. WhAM pretraining overlap is unknown. Model inference uses native audio and the codec’s standard preprocessing, which mixes channels.

Log per-seed validation reconstruction, realized activity, unused features, features firing in multiple clips, and six directional recovery scores. Compare validation distortion with training-fitted randomized PCA-32. PCA coefficients and sparse values plus indices have different storage costs. Frame-shuffle recovery is descriptive because frames within clips are correlated. Leave test scores unopened. Without independent click annotations there is no measured timing, meaning or SAE advantage. Future k comparisons should use checked inter-click intervals and identical clip-group splits.

Preflight on the actual WAVs excluded 378.wav (both channels contain only zeros). The remaining 49 clips split into 29 training, 10 validation and 10 test clips. The cohort CSV retains the silent original. The run writes split.json and exclusions.json before inference. A one-epoch synthetic smoke exercised backpropagation, checkpoint round-trip and the 32-feature cap.

Interpret recurrence at clip level. A feature firing throughout one recording can reflect background or channel conditions. Examine per-seed histories and the worst recovery direction; neither low reconstruction error nor six positive correlations establishes an acoustic category. The selection metric averages clips equally so long clips do not dominate checkpoint selection.

## Checkpoint and tuning protocol

Training writes a model and normalization snapshot every five epochs and at the final epoch. The seedN.pt file is still selected by lowest validation clip MSE. Interval snapshots support inference and comparison across epochs. Compare equally clip-weighted train and validation MSE in the same activation units. With a widening gap, keep the earlier validation minimum. If both curves are unstable, halve the learning rate first. If both still improve at epoch 50, extend the epoch budget before increasing width. Compare reconstruction differences against PCA per clip and inspect recurrence across clips before changing k. Use identical splits and seeds for every comparison and reserve test groups for the frozen decision.

## All-feature interpretation and seed consistency

For every acoustic proxy result, report per-seed performance and all three pairwise decoder cosines when available. Compare features selected independently for the same proxy. Also report whether the best cosine match is reciprocal when searching whole dictionaries; this search inflates similarities. Similar acoustic correlations can arise along different decoder directions.

feature_atlas.py screens all features on the same five discovery and five replication validation clips as autointerp.py. Select the proxy with largest absolute discovery correlation per feature. Exploratory candidate thresholds: discovery and same-sign replication mean correlation at least 0.2 in magnitude, same sign on four replication clips, and signed replication correlation at least 0.1 above the half-clip shift control. Constant clip-feature signals contribute zero. No multiplicity calibration. These hypotheses only cover level, crest factor and high-band energy. Each features CSV includes every feature, every proxy and both other seed matches.

The 32-component MCCA run uses the existing training fit and reports each of six directed validation recoveries plus frame-shuffled controls. It screens shared linear directions; it does not establish independent factors or seven-slot decomposition. timing_candidates.py independently proposes waveform peaks for review on the 50 public clips. Its span and normalized intervals assume all detected peaks belong to one coda. Inspect echoes and multiple codas and obtain independent labels before scoring. The annotation sheet remains the source for checked labels.

## Reusing the pipeline after longer training

Submit the same three-seed experiment with a different epoch budget, for example
`sbatch --export=ALL,EPOCHS=100 pilot_k32.sbatch`. The default maximum is 100 epochs with patience 20 on clip-averaged validation MSE. The job analyzes the best validation checkpoint per seed after training. Each Slurm job writes a new run directory. Five-epoch snapshots remain available for separate longitudinal work.

To analyze an existing completed run using the WhAM environment, run
`python analyze_run.py /path/to/run --out /path/to/new-report`. The default report directory is analysis/ inside the run. Supply the run's config.json, manifest and original accessible audio paths, activations.npz, three configured code arrays and matching seedN.pt best checkpoints as written by train_wham_pilot.py. A checkpoint by itself needs its corresponding codes first.

The report contains a full feature atlas for each seed, three acoustic proxy screens, pairwise decoder agreement, single-feature loudness baselines, validation recovery for up to 32 shared directions and input provenance. For comparisons across training lengths keep the audio cohort, split and architecture fixed. The timing review sheet is waveform-only and can be reused for the same clips.

## Preparing external click annotations

Start from a source-specific mapping with verified timestamp units and recording origin. Keep the original audio and annotation files. Record that evidence in data_mapping.md. The adapter expects these input CSVs:

- One row per recording in recordings.csv, with recording_id, audio_path, annotation_path, audio_sha256, annotation_sha256, session_id, label_source, and review_status. Paths may be relative to the CSV. Leave undocumented session IDs empty. Use published_reference for author-released timing labels with unknown review procedures; use human_reviewed only when human review is documented. Retain automatic detector proposals as provisional.
- One row per click in clicks.csv, with recording_id, coda_id, click_time_s, and optional caller_id. Times are seconds from the first sample of the exact referenced recording. Leave missing coda or caller IDs empty. Additional source columns, such as sheet and row identifiers, pass through.

```bash
python prepare_recordings.py source/recordings.csv source/clicks.csv prepared/
```

The default marks every recording as external for evaluation with frozen models. The adapter checks source hashes, verifies that times fall inside the audio, and writes recordings.csv and clicks.csv in a new directory. It resolves paths and adds split_group and split to both tables. For a new development cohort with at least three groups, add `--mode grouped --seed 19` to assign approximately 60/20/20 by session where documented and by recording otherwise. Extract coda or frame windows after grouping. When different recordings share an undocumented encounter, shared context can still cross recording groups.

## External annotated-click evaluation

Use the public source adapter's normalized `recordings.csv` and `clicks.csv`. The click evaluator accepts source marks labeled `published_reference` (agreement with the supplied annotations) and `human_reviewed` (documented review). Audit the source's click type, annotation coverage, time origin, review process and channel semantics before interpreting scores. The evaluator treats an unmarked frame as a comparison frame; an unmarked frame can contain unannotated sounds or even clicks. Unknown WhAM pretraining overlap and unknown overlap between differently cropped releases remain limitations. Identical pilot audio file bytes are rejected.

From the project root, set `PYTHONPATH=$PWD/vendor/wham/vampnet` and use the existing WhAM environment and FFmpeg module. To evaluate directly:

```bash
python annotated_clicks.py RUN BUNDLE MODELS LOUDNESS_BASELINE_CSV NEW_OUTPUT
```

Use the baseline CSV from the same frozen run's analysis. It records the strongest positive loudness feature selected separately per seed and the raw WhAM coordinate. The external labels never select those readouts. Alternatively, add `--annotated-bundle BUNDLE --wham-models MODELS` to analyze_run.py to generate and consume that run's discovery selections together. The default scoring split is external. Set `--split validation` (or `--annotated-split validation` for analyze_run.py) for grouped validation data.

The evaluator reads native audio on a fixed two-second grid for tiles containing source marks. It maps each absolute click timestamp to a nominal complete codec-hop bin; neural activations also receive context from surrounding frames. It drops partial final bins and tiles shorter than 0.5 seconds. Clicks sharing a frame contribute one case. In chronological order it pairs each case without replacement to the closest raw-mono RMS level in the same tile (maximum 3 dB gap), excluding all annotated frames and two frames on each side, including adjacent-tile marks. It skips cases lacking a suitable control. Coverage and actual dB differences are retained; interpret results only for matchable cases. The score is the fraction of pairs with larger activation at the source mark, ties counting one half; groups are averaged equally. The loudness-only baseline uses the actual levels after matching. Cross-seed rows give decoder cosine and within-recording correlation between the two seeds' click-minus-control margins, blank when undefined. A single recording is a mapping/feasibility check, not evidence of population generalization. The exported frame index is relative to the two-second tile and its start is relative to the recording. No inferred semantic categories enter this analysis.

The study goal, limits of frame-local interpretations, and verified coarse/fine architecture are recorded in [research_alignment.md](research_alignment.md).
