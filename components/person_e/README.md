# Person E: CLEE evidence selection

Component version: `person-e/clee:1.3.0`.

1.3.0: optional dynamic DxResult anchors (`backend.model.dynamic_DxResult_embeddings`, off by
default; see "Dynamic DxResult anchors (opt-in)" below). With the option off, behaviour and outputs
are identical to 1.2.2 apart from the producer string. The closing (official) runs used 1.2.2.
1.2.2: a dx_pair without any visual-attribute query (e.g. a non-Histologic_Type DxItem such as
Microcalcification in the CDE pipeline, which builds queries only for Histologic_Type) is skipped with
reason `no_visual_attribute_query_for_dx_pair` instead of the misleading
`upstream_visual_filter_rejected`; selection itself is unchanged.
1.2.1: transparent WSI/crop pixels are composited onto white (`contracts.imaging.to_rgb_on_white`)
instead of being turned black by dropping alpha; opaque inputs are unaffected.

This component consumes one `D.DxPairs@2.0` artifact and the matching
`H.MatchedROIs@2.0` artifact. It writes `I.CLEESelectedROIs@2.0`, preserving
all H ROIs and appending one auditable CLEE decision per diagnostic pair.

Only H events marked selected and belonging to the diagnostic pair's
`referenceWSI` are submitted. A submitted ROI receives the complete layered
`pseudo_DxPair`; `finalResult.assigned_as_ref` controls the I selected status.
An empty eligible set is a successful result and does not load the model.

## Run

From the repository or component kit root:

```bash
python -m components.person_e.clee \
  --input ../run/output/person_cde/cases/case-001/D_dx_pairs.json \
  --input ../run/output/person_cde/cases/case-001/H_matches.json \
  --output ../run/output/person_cde/cases/case-001/I_selected_rois.json \
  --config components/person_e/configs/native.json
```

The default config is a deterministic test fixture. `configs/native.json` is
the active real-inference configuration, using prefix checkpoint
`clee-261027221211` (epoch 223) and the manifest-backed
`DxItem_embeddings_2607231639.pt/` catalog. MedGemma, embedding, and CLEE
checkpoint paths are managed only there and resolve below sibling
`reference/person_e/`; runtime artifacts remain below sibling `run/`.

## Dynamic DxResult anchors (opt-in)

CLEE scores an ROI by the cosine between its item-conditioned representation
and a fixed anchor of the reported result, so a result absent from training
can still be scored once an anchor exists. With
`backend.model.dynamic_DxResult_embeddings.enabled = true` (native backend
only), a reported `DxResultCls` of a checkpoint-supported DxItem that lies
outside the checkpoint `active_DxResult_dict`, or lacks a catalog entry, is
handled as follows (`dynamic_embedding.py`, ported from the development
`dxItemEmbeddingExtractor.extract_inference_embeddings`):

1. A statement is synthesised with the pretrain templates, e.g.
   `histologic type is <result>` (`is`) and `<Result> of Histologic Type`
   (`of`); a trailing abbreviation such as `(IC)` is removed.
2. The frozen `medgemma-1.5-4b-it` base model (`AutoModel`, text-only causal
   forward, bf16, batch 1, right padding, maximum 512 tokens) encodes it. The
   anchor used by the checkpoint (`embedding_key = ["is", "eosToken"]`) is the
   final-norm last-layer hidden state at the last non-padding token, without L2
   normalisation; the tokenizer prepends `<bos>` and appends no EOS token. The
   other designs of the catalog (`meanPooling`, `PTeos`, `labelMean`,
   `anchorDelta`, `classCentered` with the fixed pretrain centroid) are stored
   as well.
3. The entry is published as type `inference` in a separate overlay catalog
   below `run/`, under a file lock. The hash-verified reference catalog is never
   written, and a pair present in both layers is rejected.

Generation runs before the CLEE model is built. The I artifact records the
setting, the overlay path, whether the result was seen by the checkpoint, and
any generated pairs (`reference_versions.clee_inference.dynamic_DxResult_embeddings`;
the case-result source is `structured_report.DxResultCls:checkpoint_unseen`).
Only the structured-report value can introduce an unseen result. With the
option off (the shipped `native.json`), behaviour is unchanged: such pairs are
skipped as `unsupported_dx_result`. Re-encoding the seven pretrain Histologic
Type statements with this code reproduces the reference catalog
(`DxItem_embeddings_2607231639.pt`) for `eosToken`, `meanPooling`, `PTeos`, and
`classCentered`. Selection quality on results unseen in training has not been
evaluated.

## Image input

When `main_info.roi_path` names an existing RGB crop, CLEE uses it. Otherwise
the component opens `stains[].filepath`, reads `level0_info.xywh`, and resamples
the level-zero rectangle to the declared main MPP. Relative data paths stay
below sibling `run`; only an absolute WSI `stains[].filepath` may remain external.

## Exact KM2 selection

Evidence retention uses exact unweighted one-dimensional two-medoids with an
L1 objective. Selection is independently scoped to each
case x DxItem x hierarchy layer:

- all layer scores are collected across every forward chunk before selection;
- only distinct-score boundaries are legal splits, so equal scores never cross
  clusters;
- each cluster medoid is its observed lower median;
- objective comparisons use exact integers derived from the IEEE-754 inputs;
- objective ties prefer the largest boundary gap, then the smallest high
  cluster, then deterministic split order;
- the high cluster is retained and promoted to the next layer.

A single candidate is selected. If all candidates have the same score, all are
selected as `undifferentiated`. There is no Top-K cap and no fallback. Selector
failures stop the component instead of silently changing the evidence policy.

`pseudo_DxPair.importance` remains the full-precision report-conditioned cosine
score. `assigned_as_ref` is the KM2 decision; `cluster`, `cluster_high`, and the
`km2` object preserve the partition diagnostics. The component does not perform
ROI classification and does not load or apply case-importance or
ROI-classification threshold bundles.

Inference uses deterministic ROI ordering and every eligible ROI. The forward
limit only divides a layer into model chunks; it never changes the KM2 grouping
scope. The native backend requires CUDA for the supplied configuration and
fails with a nonzero exit on missing assets, checkpoint inconsistency, model
errors, selector errors, or output coverage errors. It does not import or
execute DRGVLM.
