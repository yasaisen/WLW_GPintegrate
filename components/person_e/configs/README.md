# Person E configuration

`default.json` uses the deterministic fixture backend for repository contract
and pipeline tests. It does not run a neural network.

`native.json` is the active real CLEE configuration; `native.example.json`
documents the same shape. Reference paths must stay below sibling
`reference/person_e/`, and runtime image roots below sibling `run/`:

| Key | Meaning |
|---|---|
| `checkpoint_dir` | Directory containing `config.json`, `[checkpoint]best_model.json`, and the prefix checkpoint. |
| `checkpoint_config_path` | Fixture-only label-space config when no checkpoint directory is present. |
| `backend.model.weight_path` | Parent directory of `medgemma-1.5-4b-it` and, by default, the embedding catalog named by the checkpoint config. |
| `backend.model.embedding_path` | Optional explicit manifest-backed embedding catalog directory. `null` resolves its basename below `weight_path`. |
| `backend.model.dynamic_DxResult_embeddings` | Optional, native only, off unless `enabled: true`. When a reported DxResult of a supported DxItem has no anchor, generate one (see `../README.md`) into `overlay_dir`, which must resolve below sibling `run/` (e.g. `../run/cache/person_e/dxresult_embeddings`). Optional `batch_size` (1) and `max_length` (512). The DxItem label space is never expanded. |
| `image_root` | Base for relative WSI or ROI image paths. Absolute artifact paths do not use it. |
| `max_roi_dxitem_inputs_per_forward` | Positive hierarchical chunk limit. Production defaults to the checkpoint-compatible value `500`. It never samples or drops ROIs and does not change the layer-wide KM2 scope. |

Evidence selection is fixed to exact one-dimensional two-medoids (`km2_v1`),
with no Top-K cap and no fallback. It has no configurable threshold policy.
Threshold bundles are not runtime inputs.

`backend.model.device` is normally `cuda`. SDPA development runs accept
`bfloat16`, `float16`, or `float32`; the production
`attn_implementation=flash_attention_3` path requires `dtype=bfloat16`.
Production runs
on Hopper GPUs so the 500-ROI context does not materialize SDPA's quadratic
attention mask on GPU 0. The Person E image embeds the pinned `flash-attn-3`
package with inference-only Hopper BF16 forward kernels and fails fast if it
is absent, the dtype differs, or the visible GPUs are not Hopper.
Production also uses `pp_num_gpus=4`: GPU 0 owns the vision
modules and text layers are distributed as `[0, 11, 11, 12]` over GPUs 0-3.
The loader fails before loading weights unless all four devices are visible;
it never silently falls back to Transformers' automatic mapping. The
`pp_vision_split_index` value is retained for checkpoint compatibility (the
MedGemma PP4 policy keeps the complete vision tower on GPU 0).

Set `wlw_supported_dx_items` to `null` to use the checkpoint's active label
space as the authority. The active checkpoint enables both `Histologic_Type`
and `Microcalcification`. A deployment may provide an explicit list to narrow,
but never expand, checkpoint support.
