# Person A configs

- `example.json`: deterministic public contract smoke test; no external assets.
- `report_decompose.default.json`: deterministic VGHTC/CGMH rule decomposition
  ported from the lab_19 report decomposer; it has no model backend.
- `query_generation.production.json`: the production Query Generation profile
  (`backend.mode = "chunkwise_condition_classifier"`). The frozen Osler-4B
  backbone encodes each F chunk independently and a trained head predicts one of
  six conditions for every canonical visual option; any number of chunks works.

`backend` fields:

| field | meaning |
|---|---|
| `condition_mode` | `text_grounded` (default): only conditions stated by a chunk. `hybrid_zsfill` (control): additionally fill `Not_Mentioned` options from Osler's zero-shot readout |
| `model_name`, `model_revision`, `model_path` | pinned Osler-4B; must match `external-assets.yaml` and the tree manifest |
| `head_path` | directory with `head.safetensors` and `head_config.json` |
| `mention_threshold` | `"val"` = validation-tuned value stored in `head_config.json` (0.75), or a number in (0, 1) |
| `require_cuda` | fail instead of running on CPU |

Top-level `normal_default_path` points to the Normal(N) typeLevel entry used
for `Normal(N)` diagnoses. Supported classes come from `head_config.json`
(`supported_classes`); other classes are `unmapped`.

Production configs set `asset_integrity` to `enforce`. Every reference and
checkpoint path must be declared in `external-assets.yaml`, and the runtime
fails before inference when its SHA-256 differs. `record_only` is reserved for
synthetic tests; it never disables model-tree verification. The visual
attribute template is condition-free.

Production paths are logical sibling paths under `../reference/person_a/`. No
runtime token or model download is required or supported. Framework caches, if
needed, stay under `run/`. See `../LOCAL_MODELS.md` and
`../QUERY_GENERATION_GUIDE.md`.

Configs must not contain credentials, developer home directories, report data,
WSI data, or model files.
