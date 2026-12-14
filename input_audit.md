# WhAM pilot input audit

The project supplied only implementation_plan.md (SHA-256 25961bc872c90ee28d7dd54afa86f8a2bde40fc5d4ab01fb29e5528d16d81c30). No cached SAE arrays, acoustic labels or training-overlap records accompanied the plan.

The target is [Project CETI WhAM](https://github.com/Project-CETI/wham). The plan identifies [weight record 17633708](https://zenodo.org/records/17633708) and the [DSWP audio collection](https://huggingface.co/datasets/orrp/DSWP). The initial test was offline. The follow-up preparation covers a public-audio model smoke test.

The correspondence run needs three cached WhAM SAE code matrices, their row IDs, independently initialized SAE provenance, the common model revision and hook, preprocessing, and a grouped split manifest. Source activations and SAE decoders are additionally needed for activation reconstruction. Independent acoustic labels and segment boundaries are missing for acoustic baselines. Session mapping and pretraining overlap are unknown.

CPU smoke environment was x86_64 AMD EPYC 7643, Python 3.6.8 and NumPy 1.14.3. The workspace filesystem reported 3.2 TiB available (shared capacity). nvidia-smi could not reach the driver.

## Run the minimal correspondence test

Run `python3 -m unittest -v test_wham_poc` for a temporary synthetic bundle with independently permuted row orders. For real inputs, copy wham.template.json beside the caches as config.json and fill in the measured metadata. All three views must share the stated WhAM revision, hook, preprocessing and SAE configuration. Record each independent training seed. Each NPZ contains a Unicode sample_id vector and a finite numeric codes matrix (samples × features). Hash the entire NPZ using SHA-256.

The CSV header is `sample_id,source_id,recording_session,clip_group,split,label_source,audio_path`. Use train, validation and test. Assign whole sources or sessions together. For exploratory clip splits supply precomputed duplicate-aware clip groups. Keep tokens from each clip together. Prepare these splits upstream.

Run `python3 wham_poc.py config.json > validation_metrics.csv`. The evaluator standardizes each view on train, keeps up to 32 training principal directions per view and fits one shared direction using regularized multiset CCA. Each ordered pair gets a training-fit slope predicting a reference-view score from a source-view score. CSV rows report validation R² and a deterministic row-shuffle diagnostic. Blank scores indicate constant or near-constant reference targets. Row shuffles are only a smoke control for token data. Reserve `--split test` for a frozen configuration.

This first slice covers linear correspondence. Reconstruction, acoustic baselines, group uncertainty and annotation remain later pilot work.

## WhAM preparation update

The user confirmed that the three existing SAEs were trained for a different task. The whale experiment requires three newly initialized SAEs trained on the same WhAM training split. The synthetic offline evaluator remains available for testing the correspondence code.

Checked out Project-CETI/wham at 00a8b787c040db23cd51ac4417481a09ac354985 under vendor/wham. The Zenodo API metadata in assets/zenodo.json lists CC BY-NC-ND 4.0 for the weights. The coarse embedding path needs coarse.pth and codec.pth. DSWP audio is attributed to the Dominica Sperm Whale Project (orrp/DSWP, CC BY 4.0). Dataset revision a2e5d6dd02fc60343e1288c33314e14e8b7aa5be contains 1,501 WAVs. The smoke clip 1.wav is mono, 44.1 kHz, 2.189887 s. The script checks its SHA-256 against the published LFS object hash.

The project quota differs from filesystem-wide free space. Large local runtime files use node-local scratch. This run used /tmp/wham-poc.QCrE2o. For a fresh environment use an available scratch directory, load the cluster modules, and run from the project root:

```bash
module load uv/0.7.13-GCCcore-14.2.0 FFmpeg/7.1.1-GCCcore-14.2.0
work=$(mktemp -d /tmp/wham-poc.XXXXXX)
export UV_CACHE_DIR="$work/cache" UV_PYTHON_INSTALL_DIR="$work/python"
uv venv --python 3.9.23 "$work/venv"
export VIRTUAL_ENV="$work/venv"
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.4.1 torchaudio==2.4.1
uv pip install -r requirements-wham-cpu.txt
for weight in codec coarse; do
  curl -fLsS --retry 2 "https://zenodo.org/api/records/17633708/files/$weight.pth/content" -o "$work/$weight.pth"
done
PYTHONPATH="$PWD/vendor/wham/vampnet" "$work/venv/bin/python" wham_smoke.py "$work" assets/wham_smoke.npz
```

The adapter uses the coarse transformer's returned activation at zero-based index 10, following the upstream embedding wrapper. It passes the native waveform directly to Interface.encode, which resamples to the codec rate, mixes to mono, normalizes to -24 and limits peaks. It keeps individual frames without trimming or pooling. This smoke path skips the downstream classification wrapper's additional 16 kHz processor.

The separate inspection cohort uses seed 19 and sorted filenames before sampling. Run prepare_audio.py with the pinned assets/dswp.json inventory to fetch the clips and initialize a blank human annotation sheet. Filename numbers carry no session information.

The CPU model smoke run passed both published checkpoint MD5 checks and wrote assets/wham_smoke.npz (SHA-256 6502a3b68083a71a8b03d9f9e3d301e59a6910663273cd994b4c174d51af858d). Reopening the cache verified 126 unique frame IDs and a finite, nonconstant float32 matrix of shape (126, 1280). The loaded codec uses 44,100 Hz. All 50 inspection WAVs decoded, had distinct file hashes and ranged from 1.302 to 2.379 seconds. The sample includes mono and stereo recordings at rates from 44.1 to 120 kHz. Annotation fields are blank.

## Public alternatives and reasons for later CETI outreach (27 November 2026)

The missing exchange context applies to the public orrp/DSWP snippets used here. The dataset card reports no per-file metadata or behavioral context. The local annotation sheet is a review template. Detector peak times are provisional. [DSWP card](https://huggingface.co/datasets/orrp/DSWP)

For an independent acoustic test, Sinha and Chavan report a public collection of 33 remote WAV and 30 tag FLAC recordings with click-time annotations and a supplementary recording-to-annotation manifest. Start by verifying one pair, time origin, units, coda grouping, annotator provenance, hashes and reuse terms. Preserve original recording IDs and split by session when documented. An ordered sequence alone does not identify the caller or establish behavioral context. [Study](https://arxiv.org/abs/2606.16084) · [Source collection](https://drive.google.com/drive/folders/1HkGZcpYbrft3pGtqdt45bUZXVcrJVrdm)

For exchange-level questions, inspect the public Sharma et al. timing and interaction data. CETI also publishes coda-vowel and focal-coarticulation metadata. Both are useful sources of hypotheses and published labels. A verified bridge from these records to our numbered DSWP WAVs remains missing. [Exchange dataset](https://github.com/pratyushasharma/sw-combinatoriality) · [Vowel dataset](https://github.com/Project-CETI/coda-vowel-phonology)

Later CETI request: Can the public clip IDs be mapped to original recording, time offset, encounter/session, and coda ID? Where available, can those IDs be linked to caller attribution with confidence, adjacent codas, and documented field observations? Which files overlap WhAM pretraining? A small deidentified aligned subset and annotation/evidence definitions would allow session-held-out testing and an audit of which contextual claims the recordings support.

The November mapping checks and source-level provenance are documented in [the recording audit](data_mapping.md) and [the coda table audit](coda_table_mapping.md).
