# Person D configuration

`native.json` is the production configuration. Model and prompt paths must
remain below sibling `reference/person_d/` and are verified by SHA-256.

Since 2.1.0 (absence fallback added in 2.2.0, multi-label output in 2.3.0), `native.json` and `native.extraction_eval.json` set
`decision_policy: "ensemble_assessability"` with
`views: ["global_pad", "native_s224", "mpp1_s224"]` (see the component README).
For that policy `window_size`, `stride` and `query_text_*` are validated but
not used for scoring (`target_mpp` still sets the WSI read resolution of the
standalone CLI); templates and assessability prompts live in the prompt metadata
(`conchScoring`, version 1.2.2). Configs without `decision_policy` (or with
`legacy_v0_attribute_specific_rule_engine`) run the v0 rule engine described
below.

The v0 rule engine supports two prompt modes:

- `query_text_mode: "index"` (production default): use only
  `visualRetrieval[query_text_idx]`. The historical configuration is index 2.
- `query_text_mode: "all"`: average all query similarity matrices pointwise
  within each option, then apply the same v0 rules. A complete example is
  provided in `native.all.example.json`.

Both modes query every controlled option, including `Absent` and
`Unable to confirm`. They use p5/p95 normalization, relevant masks,
mean/top-5 aggregation and the attribute-specific v0 multi-label rules.

Fixed production geometry is target MPP `0.5`, window `448`, stride `56`.
`batch_size` may be lowered to fit VRAM without changing decision semantics.
`native.json` keeps the conservative production batch `16`; the
`native.extraction_eval.json` profile uses the historical v0 batch `128` for
offline GPU evaluation.
Missing source MPP is represented as `1.0` by the D-only input adapter;
explicit zero, negative, non-finite or malformed MPP is rejected.
