Codex task: whale SAE pilot and offline correspondence test
Prepared 19 November 2026. This is an implementation brief, not experimental results.
Goal and first action
Build a reproducible test of whether SAEs expose repeatable, useful sperm-whale sound patterns. Prepare evidence suitable for discussion with CETI. Do not claim translation or meaning from acoustic labels.

Start by inventorying supplied files and writing input_audit.md. The user says three independently trained SAEs and offline transformer activations exist, but no checkpoints or activation arrays were supplied in this conversation. Do not invent their model, layer, dataset, or paths. Implement input validation and synthetic tests while reporting missing inputs.

Keep two tracks separate:
- A: existing offline representations. No transformer inference or SAE training. Small analysis fits are allowed. Existing frozen SAE encoding of cached activations is allowed only if the user's inference restriction permits it; otherwise require cached SAE codes.
- B: whale application. Reuse whale-specific caches and SAEs if supplied. Otherwise WhAM inference and three SAE training runs are new work outside the strict offline scope. Prepare the adapter/config, but mark actual execution as requiring this scope change. Do not apply text SAEs to WhAM vectors.
Verified resources and access limits
Sources checked on 19 November 2026:
1. Code: https://github.com/Project-CETI/wham
2. Weights: https://zenodo.org/records/17633708 (listed total 3.1 GB; codec, coarse, c2f, wavebeat files). Public listing verified; downloading/loading was not tested here. Inspect actual license terms; the code license does not automatically cover weights.
3. Audio: https://huggingface.co/datasets/orrp/DSWP — 1,501 clips, about 45 minutes, 585 MB, CC BY 4.0. Each clip contains at least one coda. All are from one vocal clan/region. The card explicitly says no per-file metadata or behavioral context. The dataset viewer shows audio, not rhythm/social-unit labels. Numerical filenames are not verified session IDs.
4. Related public data: https://github.com/pratyushasharma/sw-combinatoriality and https://www.nature.com/articles/s41467-024-47221-8 . Inspect table columns and provenance before use. A mapping to DSWP WAV filenames has NOT been established; never join by row number or filename resemblance.
5. Theory: https://www.sameisenstat.net/doc/condensation.pdf , Definition 5.8 and Theorem 5.10.
The private DSWP+CETI annotations block full reproduction of WhAM's downstream benchmark. They do not block an unlabeled audio pilot or an independently annotated acoustic pilot. Missing session IDs block a verified session-held-out claim. Missing behavior/context blocks a meaning-decoding claim. Public WhAM pretraining overlap is unknown: distinguish probe-held-out from base-model-unseen data.
Deliverables and order
1. input_audit.md: resource versions/checksums, schema, shapes, sample matching, metadata/labels, restrictions, environment, CPU/GPU and storage, exact missing inputs. No heavy training until basic loads succeed.
2. CPU smoke tests with synthetic matched representations and an offline evaluator accepting real caches. Produce no fictional results when inputs are absent.
3. One baseline table and tradeoff plots on real supplied inputs, if available.
4. Optional public-audio pilot under track B, only after its prerequisites are met.
5. report.md, a runnable notebook, config, pinned dependencies, commands, metrics CSV, and 10 examples chosen by a fixed rule including failures. Draft an outreach paragraph; do not send messages.
Input contract
Use a manifest with sample_id, source_id (nullable), recording_session (nullable), split, label_source, and audio path where applicable. Store activation/code arrays separately with shape, dtype, model revision, layer/hook, SAE seed/config, preprocessing, and hashes. Require a bijective sample-ID alignment for all three codes. If sample units are tokens, keep all tokens from the same clip/document in one split. Record SAE training data overlap if known.

Define observables explicitly. For same-space SAEs, use their code vectors Z1,Z2,Z3 as the representation-correspondence observables and separately report reconstruction of source activation H. For different spaces specify X1,X2,X3 and why samples correspond. These choices do not automatically instantiate every condition of the theorem.
Data split and public-audio fallback
Use 60/20/20 train/validation/test at independent source level if known. Otherwise remove exact duplicates and group detected near-duplicates, then use a fixed clip-group split labelled exploratory. This cannot remove unknown session effects. Never treat filename order as session evidence. Split BEFORE SAE fitting, preprocessing, PCA, alignment, feature selection, bins, or probes. For existing SAEs disclose any pre-existing overlap.

For unlabeled public WAVs, first sample 50 clips using a fixed seed for feasibility inspection. Create an annotation table for coda boundaries, click times, count, overlap/echo ambiguity, and confidence. Automatically proposed times are provisional until independently checked. Do not ask the agent to pretend it performed expert annotation. Select labels without looking at SAE activations. Expand to a fixed 300-clip annotation pilot only if annotation is feasible; retain exclusions and reasons. Double-check at least 20% with a second human annotator if available, otherwise record the limitation.

Primary fallback task: click-count classification on clean, single-coda segments. Secondary: coda duration and normalized inter-click intervals (ICIs). These are acoustic tasks, not established semantic categories. Rhythm classification is conditional on a defensible published label mapping or independent annotation protocol. Do not derive target labels from SAE clusters.
Baselines and main experiment
Compare the same linear probe family and tuning budget on raw frozen activations, PCA, random projections, each SAE separately, and shared SAE components. Include direct waveform click detection and simple timing/spectral features for acoustic tasks. Report full raw-activation performance as well as matched dimensions; sparse code dimension, active entries, and stored bits are different budgets.

Tune only on validation. Use budgets 4, 8, 16, 32, 64 where sample rank permits. Freeze one primary metric/config before test evaluation. For classification report macro-F1, per-class recall, confusion matrix, class counts, and paired bootstrap differences at the highest known independent group level. For continuous targets report MAE and R2. Use identical samples for comparisons. Check noise level, clip length, recording texture and background as possible shortcuts.

Suggested application success threshold: at least +0.05 macro-F1 over the strongest matched-budget baseline, with a paired 95% interval excluding zero. This is a chosen engineering target, not a scientific constant. An alternative predeclared success is equivalent accuracy within 0.02 using substantially fewer active features, accompanied by independently checked pattern examples. Do not choose whichever criterion wins after seeing test data. Public clip-split results remain preliminary even when they meet thresholds.
Correspondence and candidate construction
Start with regularized multiset CCA on standardized training codes, with training-only rank reduction when needed. Allow feature groups rather than one-to-one matching. Learn all-three shared directions, then pairwise residual candidates, then private components. Residualization removes linear prediction only; it does not establish conditional independence. Repeat pair extraction orders and report instability. Compare with direct linear maps and matched-capacity PCA/random projections so a general linear alignment is not mistaken for an SAE-specific discovery.

Use seven possible slots Y123, Y12, Y13, Y23, Y1, Y2, Y3; empty slots are allowed. Fix a reference target for each candidate on training data and use separate predictors from each designated view. Do not score a predictor against a target that contains that same predictor's output; rotate reference views and report held-out direction-specific recovery. Never use all three test representations to construct the target and then call that single-view recoverability without a leakage audit.

Report recovery R2 per nonconstant component and each required direction, with uncertainty. Proposed initial target: R2 >= 0.8 in every required direction, clearly above shuffled-match controls. Do not average away a failing view. Reject constant latents as evidence of shared content. Reconstruction uses only assigned slots: e.g. Z1 from Y1,Y12,Y13,Y123. Also report source-H reconstruction where defined. Measure what each slot adds by removing it and comparing reconstruction. Do not infer necessity from labels alone.

For storage comparison count quantized values, indices, masks, metadata, and amortized fitted decoder parameters under a stated coding scheme. Plot distortion against actual bytes; do not claim fourfold compression from a fourfold dimension reduction. Earlier '25% bits and within 10% PCA error' was only a proposed target and must be operationalized against a stated reference. Report sparsity and quantization losses separately.
OMC: a small, optional diagnostic
Use Definition 5.8 exactly: for every A, test I(Y_A; joint Y_F | joint Y_S), where F contains ALL subsets incomparable with A, and S all strict supersets of A. Testing pairs alone misses joint dependence. For example A=12 gives F={13,23,3}, S={123}.

Keep this diagnostic small: begin with one binary variable per slot and a clearly stated restricted construction. Full SAE vectors are too high-dimensional for naive frequency estimates. Fit bin cutoffs on training data; repeat 2 and 3 bins only if occupancy supports it. Conditioning cells must have adequate sample counts. Report sparse cells and estimator sensitivity. Continuous residual correlations may be reported separately, never called OMC verification.

Calibrate on known synthetic shared/private-factor data, independent views, shuffled matches, and an XOR-type joint-dependence counterexample. Measure false positives and power at the real sample size. Use group-aware uncertainty where possible and simultaneous bounds across tested conditions. A proposed upper-bound target of 0.05 bits is meaningful only if synthetic power/bias checks support measuring that scale. Otherwise mark OMC INCONCLUSIVE. Failure to reject dependence is not evidence of independence. Offline results can support approximate consistency, never prove the theorem.
Hidden pitfalls / stop rules
- Three SAEs on the same H are transformations of the same information source: shared signal is expected and alone does not support whale meaning or a special condensation claim.
- More tokens are not more independent codas; bootstrap clips/sessions, not frames.
- Audio snippets may contain multiple codas, other whales, echoes, silence, or handling noise. Count labels need explicit segmentation.
- Do not resample, average channels, remove silence, or pool activations without recording the rule and verifying that timing/spectral cues survive. Use the model's actual input contract.
- New SAEs require independent initialization and matched hyperparameters/training data. Sequential checkpoints are not three independent runs.
- If raw/PCA/timing baselines match SAE performance, report no demonstrated SAE advantage. Do not rescue the claim with selected attractive examples.
- Poor CCA recovery refutes this linear construction, not all possible shared information or Condensation Theory.
- If session IDs or adequate independent samples are missing, downgrade the claim; do not manufacture confidence.
- Continue independent implementation work when data are missing. Finish with an exact missing-input list and commands that become runnable when supplied.
CETI request after the pilot
Prepare a short factual draft with the baseline table and examples. Ask for: a mapping of public clip IDs to session IDs; whether public clips overlap WhAM training; available rhythm labels/click times and coda boundaries; and, if appropriate, a small held-out labelled set or cached activations. Explain the goal as testing reproducible acoustic features. Do not claim language translation or send the draft without an explicit sending instruction.