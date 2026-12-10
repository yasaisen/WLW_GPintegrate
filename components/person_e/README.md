# Person E: CLEE evidence selection

Component version: `person-e/clee:1.2.2`.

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
