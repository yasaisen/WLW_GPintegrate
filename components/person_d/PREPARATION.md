# Person D preparation and delivery

Person D 2.0 uses the historical CONCH v0 rule engine within the lab24 split
artifact boundary.

| Entrypoint | Inputs | Output |
|---|---|---|
| `components.person_d.visual_attribute_extraction` | `E.ROIs@2.0` | `J.VisualAttributes@2.0` |
| `components.person_d.matching_filter` | J + `G.VisualAttributeQueries@2.0` | `H.MatchedROIs@2.0` |
| `components.person_d.visual_filter` | E + G | `H.MatchedROIs@2.0` |

## Extraction semantics

For every ROI:

1. Resolve source MPP; a missing value becomes `1.0`, while an explicit
   invalid value is rejected.
2. Resample to fixed MPP `0.5` and enlarge the shortest side to 448 if needed.
3. Generate complete `448 x 448` windows at stride `56` in row-major order.
4. Encode every option with CONCH. Production uses query index 2; all-query
   mode pointwise-averages the query matrices per option.
5. Apply per-option p5/p95 normalization and group-specific relevant masks.
6. Apply the exact v0 mean/top-5, absence, spike and attribute rules.
7. Write the one-to-three selected labels and full rule audit to J.

Production defaults:

```text
target_mpp=0.5
window_size=448
stride=56
batch_size=16
query_text_mode=index
query_text_idx=2
```

## Matching semantics

Matching is ROI- and query-level. Every `Must_True` option must be observed,
and no `Must_False` option may be observed. High/Low/Negligible/Not_Mentioned
conditions do not replace Must gates.

## Assets and verification

Required external assets:

```text
reference/person_d/checkpoint/conch_vit_b16.bin
reference/person_d/template_ref/visual_attribute_prompts.json
```

Build and test:

```bash
docker build --no-cache \
  -f components/person_d/Dockerfile \
  -t wlw/person-d:2.3.0-lab24-production .

python -m unittest discover -s components/person_d/tests -v
python -m unittest tests.test_d_pipeline -v
```

The production smoke test must load the real checkpoint offline, run at least
one ROI, validate J, and confirm the recorded algorithm, MPP scaling and v0
rule provenance.
