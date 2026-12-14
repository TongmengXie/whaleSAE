# What the WhAM SAE experiment should tell us

The aim is to discover reproducible properties of sperm-whale communication that a human listener or linguist can recognize, describe and test. A useful result would identify a recurring timing contrast, show where it occurs in real codas, and predict the same contrast in other recordings. A semantic interpretation also needs aligned evidence about who did what in the interaction.

| Concern | Consequence for the experiment |
|---|---|
| Three hand-inspected features give little information about 7,680 feature instances. | Screen the full dictionaries, report coverage and null results by seed. For free-form interpretation, select a reproducible sample spanning common, rare and previously unresolved features. Report how many were selected and how many yielded descriptions. |
| Proxy names and researcher-written hypotheses can be mistaken for discoveries. | Keep source annotations, calculated measurements, model-generated descriptions and blinded scores in distinct fields. Give the explainer examples and allow abstention. Compare frozen descriptions with loudness and timing baselines. |
| A 300 ms panel can cut the relevant unit in half. | For coda timing use source-grouped clicks from first to last, retain the full interval sequence, and use the native token grid only to retrieve activations. Report the span, padding and pooling. Neighboring codas and caller attribution are needed for exchange hypotheses. |
| A frame-indexed layer activation can depend on distant context. | Use “activation at frame t.” To localize its cause, preserve the target tokens and alter preceding/following context, then reverse the intervention. Keep inference mode, token positions and crop length fixed and include sham changes. |
| Shared features or low reconstruction error can be acoustically trivial. | Compare raw WhAM, timing and level readouts on identical examples. Report all seed pairs. Preregister a recording-held-out test before interpreting agreement as generalization. |
| We lack verified behavioral context aligned to the pilot clips and the mapped timing recording. | Limit claims to acoustic organization. For communicative function, obtain synchronized behavior, exchange order and caller evidence with documented uncertainty. Public contextual tables are described in data_mapping.md. |

## Verified architecture and scope

The tokenizer uses residual vector quantization. Each nominal 17.4 ms step has 14 discrete codebook indices. The coarse masked-token transformer uses four indices per step. The separate coarse-to-fine transformer conditions on the four and predicts the remaining ten. During generation the models score masked locations in parallel and iteratively update tokens. The separation is across codebook depth at each time, not two different time grids.

The local coarse checkpoint records 20 layers, four codebooks and zero conditioning codebooks. The released fine configuration specifies 14 total and four conditioning codebooks; this pilot has not loaded the fine checkpoint. The pinned transformer enables bidirectional self-attention. Our SAE input is a layer-10 activation from one forward pass on observed coarse codes; the iterative generation loop is not used for extraction. The entire supplied crop is potential context. Actual dependence is an empirical question.

Coarse codes might favor timing structure and residual codes might emphasize spectral details. Neither stage has a linguistic or spectral-only objective. Start with the existing coarse SAEs. Compare stages on the same annotated codas using frozen raw probes first, and train separate SAEs only if that comparison warrants it.

Sources: [WhAM §3.1](https://arxiv.org/abs/2512.02206), [original VampNet](https://arxiv.org/abs/2307.04686), [pinned transformer](https://github.com/Project-CETI/wham/blob/00a8b787c040db23cd51ac4417481a09ac354985/vampnet/vampnet/modules/transformer.py#L510), [local coarse config](vendor/wham/vampnet/conf/vampnet.yml), [local fine config](vendor/wham/vampnet/conf/c2f.yml).

## Current interpretation boundary

Slurm 39124168 screened all 2,560 features in each of three seeds. The source supplied click groups. The input included 0.5 s padding on either side; the readout averaged frame activations across the first-to-last annotated click span. Of 91 rows, 68 served discovery and 22 served evaluation in later audio; one crossed the separation guard. The five measured descriptors were count, click span, median interval, interval variability and sound level. The CSV reports exploratory rank correlations. These statistics do not constitute free-form model explanations or independent-recording validation. Averaging can hide order and click-position selectivity. [Screen](autointerp/codas-39124168/features.csv)

### Quick reference: which transformer did our SAEs use?

All three whale SAEs (seeds 17, 29, 43), including the longer runs, used **only the coarse-token transformer**, at zero-based layer index 10 (the 11th block). The trainer passes the first four observed codec indices per time step through `net.coarse` and reads `layers[10, 0]`. [Extraction code](train_wham_pilot.py#L162)

During generation, WhAM predicts many masked tokens per pass and iteratively fills the token grid. The four coarse RVQ indices give an initial approximation; the other ten refine it. Calling these “rough sound” and “added fidelity” is an intuition about reconstruction. The hidden units in either transformer can also carry contextual information. A feature firing at time t identifies **where its value was read**. Establishing which sound caused it requires changing the sound or context and measuring the effect.
