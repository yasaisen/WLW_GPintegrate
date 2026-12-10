# Person D: CONCH visual attributes

Person D 2.3 provides two CONCH decision policies inside the lab24 contracts:

1. `visual_attribute_extraction`: `E.ROIs@2.0` -> `J.VisualAttributes@2.0`
2. `matching_filter`: `J.VisualAttributes@2.0` +
   `G.VisualAttributeQueries@2.0` -> `H.MatchedROIs@2.0`

`visual_filter` remains the compatibility E+G->H entrypoint.

## Production policy: `ensemble_assessability` (2.3.0+, default)

Selected by `extraction.decision_policy = "ensemble_assessability"` in
`configs/native.json` and `configs/native.extraction_eval.json`. No model is
trained; every score is a CONCH image/text cosine similarity.

1. **Views.** Each ROI is encoded by CONCH in three views: the whole ROI padded
   to a white square (`global_pad`), 448 px windows at stride 224 on the ROI as
   given (`native_s224`), and the same windows after bicubic rescaling to MPP
   1.0 (`mpp1_s224`; missing MPP is represented as 1.0).
2. **Prompt ensemble.** Each non-neutral option has one text prototype: the
   re-normalised mean CONCH text embedding of all of its `visualRetrieval`
   queries (prompt metadata 1.2.2: three descriptive queries plus two
   caption-style queries) rendered through every
   `conchScoring.promptTemplates` template.
3. **Option probabilities.** Per window, softmax over the attribute's options of
   the cosine similarities scaled by CONCH's own learned logit scale; averaged
   over windows, then over views.
4. **`Unable to confirm` is a fallback, not a text query.** Its score `u` is the
   CONCH evidence that the structure the attribute describes cannot be assessed:
   relevant-structure prompts versus non-assessable prompts (adipose, blur,
   blank background, crush artifact) with equal prior, using the top 25 %
   relevance windows of the unpadded views (`conchScoring.assessability`).
5. **Absence fallback (2.2, `conchScoring.absence`).** For attributes whose
   absence option is labelled `Absent` or `Absent, ...` (a lexical, attribute-
   agnostic rule; `Absent/Sparse` and `Visibly Absent` are not absence options),
   presence is decided first: per window `1 - softmax([absent + log m,
   positive_1..m])[0]` (equal prior absent vs present), averaged over the top
   25 % windows of each unpadded view. Then `p(absent) = 1 - presence` and each
   positive option gets `presence * p(option | positive options)`.
6. **Decision.** Option scores are `(1 - u) * p`; `Unable to confirm` keeps score
   `u` in `scores`. It is predicted exactly when `u` exceeds the best option
   score, so the Exp-6 ranking surface and the final label agree. Otherwise the
   top option is predicted.

7. **Multi-label output (2.3, `conchScoring.multiLabel`).** For `morphology`
   attributes (prompt metadata `type`), up to the legacy rule `max_labels`
   options are output; with `ordinalAdjacent`, `ordinal` attributes may add the
   grade adjacent to the top grade (at most two labels). A further option is
   added when its score is at least `ratio` (0.5) times the top score and above
   `u`. Absence options and `... Not Otherwise Specified` never join a
   multi-label set; `Unable to confirm` fallbacks stay single. `scores` (and so
   hit@K) are unaffected. Most added labels express uncertainty between two
   candidates rather than two co-occurring findings.

J stores `scores` for every vocabulary option (including `Unable to confirm`)
and a `visualAttributeMaxDecision` (`best_scored_option`, `threshold = u`,
`fallback_used`, `fallback_label`). Implementation: `ensemble_scoring.py`
(pure numpy) and `ensemble_extractor.py`.

## Legacy policy: `legacy_v0_attribute_specific_rule_engine` (2.0.0)

Selected when `decision_policy` is absent or set to the legacy value (see
`configs/native.index-2.example.json`, `configs/native.all.example.json`). It
ports `R27_MVLM_CONCHSlidingWindow_v0.0_2603180213.py`:

1. Uses MPP `1.0` only when source MPP is absent, then bicubic-resamples to
   the fixed target MPP `0.5`. Explicit invalid MPP values fail validation.
2. Enlarges an ROI whose shortest side is below 448 pixels.
3. Scans complete `448 x 448` windows in row-major order at stride `56`.
4. Encodes every controlled option, including `Absent` and
   `Unable to confirm`, with CONCH.
5. Applies per-option p5/p95 robust min-max normalization and constructs the
   v0 relevant-window mask.
6. Applies the v0 mean/top-5 aggregation, absence resolution, spike pruning,
   single/multi-label selection and attribute-specific custom rules.

`query_text_mode=index` with `query_text_idx=2` reproduces the historical v0
run. With prompt metadata 1.2.2, `query_text_mode=all` averages all five
queries of non-neutral options (three for `Unable to confirm`).

Under the legacy policy, J stores final multi-label predictions, raw option
maxima for Exp-6 Hit@K, per-query maxima and complete rule audit parameters. Full matrices and
heatmaps exist only in memory and are not written to production artifacts.

## CLI

```bash
python -m components.person_d.visual_attribute_extraction \
  --input ../run/output/pipeline/cases/CASE/E_rois.json \
  --output ../run/output/pipeline/cases/CASE/J_attributes.json \
  --config components/person_d/configs/native.json

python -m components.person_d.matching_filter \
  --input ../run/output/pipeline/cases/CASE/J_attributes.json \
  --input ../run/output/pipeline/cases/CASE/G_queries.json \
  --output ../run/output/pipeline/cases/CASE/H_matches.json \
  --config components/person_d/configs/native.json
```

Matching is ROI-level and evaluated per ROI x query with policy
`positive_non_null_condition_hit` (since 2.4.0):

1. Each predicted label of each attribute is looked up in the query criteria.
   `Must_True`, `High_Possibly_True` and `Low_Possibly_True` are positive hits;
   `Must_False` is a Must_False hit; `Negligible`, `Not_Mentioned` and labels
   without a condition (e.g. `Unable to confirm`) are neutral.
2. A positive hit on a *null option* does not count as selecting evidence.
   Null options are the exclusion-type subset of each attribute's `normal`
   options (e.g. `Absent`, `Absent/Sparse`, `Inconspicuous`,
   `Absent, No tumour`), listed in
   `reference/person_d/template_ref/visual_attribute_null_options.json`
   (configured by `matching.null_options_path` / `null_options_sha256`; built
   from `analysis/[meta]visualAttrs_v1.2.1_clean.json`). Normal but
   non-exclusion options (e.g. `Cuboidal`, `Round/Oval`, `Fibrofatty`) still count.
3. The ROI is selected when it has at least one positive hit on a non-null
   option. Criteria whose DxResult is `Normal(N)` are exempt (absence of
   findings is the evidence for Normal), so any positive hit selects there.
   Must_False hits never veto.
4. Otherwise the ROI is rejected with reason `only_null_option_positive_hits`,
   `no_positive_hit_must_false_present` or `no_positive_or_must_false_hit`.
5. Each event records `n_positive_hits`, `n_positive_non_null_hits`,
   `n_positive_null_hits`, `null_exempt`, `n_must_false_hits`,
   `n_observed_labels`, the hit labels (null hits suffixed `:null_option`) and
   `score = counted positive hits / n_observed_labels` (offline ranking only).
   H `reference_versions.visual_attributes_matching_filter` embeds the null
   option list and its SHA-256.

Multi-label predictions are handled as sets (each distinct label counted once).
2.3.0 used the strict `strict_must_true_and_must_false` policy (all Must_True
present and no Must_False); extraction is unchanged between 2.3.0 and 2.3.1.
2.3.2 composites transparent WSI/crop pixels onto white (`contracts.imaging.to_rgb_on_white`)
instead of dropping alpha (which turned them black); opaque inputs are unaffected.
2.4.0 changes matching only (null-option rule above; 2.3.1–2.3.2 used
`any_positive_condition_hit`, where any positive hit selected). Extraction is
identical to 2.3.2, so `native.json` lists
`extraction_compatible_producers: ["person-d/conch-prompt-ensemble:2.3.2"]`
and runners may load 2.3.2 J artifacts via `--load-visual-attribute-path`.

## Assets and Docker

The image does not contain model assets. Mount sibling `reference/` at
`/reference` and `run/` at `/run`. Production requires the checkpoint and
prompt metadata listed in `external-assets.yaml`.

```bash
docker build --no-cache \
  -f components/person_d/Dockerfile \
  -t wlw/person-d:2.4.0-lab24-production .

python -m unittest discover -s components/person_d/tests -v
```
