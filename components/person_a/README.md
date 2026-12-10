# Person A: Report Decompose and Query Generation

Component version: `0.11.2`

0.11.2 (report_decompose producer `person-a/report-decompose:0.10.1`; query generation unchanged,
producer stays `person-a/query-generation:0.11.1`): every DxItem record carries
`referenceWSI_status` (`matched`, `no_stated_block_match_all_wsi`, `no_reference_type_match_all_wsi`).
An empty `referenceWSI` means "every WSI" downstream; the status and a warning log line make that
fallback visible. referenceWSI values themselves are unchanged.

0.11.1: only a per-chunk readout-marker mismatch (`ChunkReadoutMarkerError`) is a
case-local, skippable query-generation failure; head/template/backbone mismatches now stop the run.

## Interfaces

| Entrypoint | Input | Output |
|---|---|---|
| `components.person_a.prepare_case_list` | `B.ReportTables@1.0` | `CaseListInput@1.0` batch |
| `components.person_a.report_decompose` | one `CaseListInput@1.0` case | `D.DxPairs@2.0` |
| `components.person_a.query_generation` | `D.DxPairs@2.0` + `F.Chunks@2.0` | `G.VisualAttributeQueries@2.0` |

`report_decompose` and `query_generation` handle one case per invocation.
`pipeline/run_pipeline.py` performs multi-case fan-out. Its default `production`
profile invokes the component in Docker with the production configs and mounted
external references; `--profile example` selects the dependency-free repository
examples used by contract tests. Inputs are identified by contract, not
command-line order.

## Behavior

- VGHTC and CGMH: use the complete deterministic rule parser ported from
  `lab_19/metadata/analysis/report_decomposer.py`; Report Decompose has no
  language-model backend.
- Normalize Histologic Type to `Normal(N)`, `Pathological Benign(PB)`,
  `Usual Ductal Hyperplasia(UDH)`, `Flat Epithelial Atypia(FEA)`,
  `Atypical Ductal Hyperplasia(ADH)`, `Ductal Carcinoma in Situ(DCIS)`,
  `Invasive Carcinoma(IC)`, or `Others(O)`; keep other diagnostic items as
  free text.
- Preserve case, block, stain, WSI identity, and WSI filepath in D.
- Generate G from D and Person B's F chunks with the chunkwise condition
  classifier: every chunk is encoded independently by the frozen Osler-4B
  backbone with all 138 template options appended, and a thin trained head
  predicts one of six conditions per option. Chunks are merged per option by
  the chunk most confident that the option is mentioned, so any number of
  chunks works. The inference template contains no subtype conditions.
- Supported classes (head `supported_classes`): IC, DCIS, ADH, FEA, UDH, PB.
  `Normal(N)` copies the typeLevel Normal entry (the single condition reference
  used at inference); other classes such as `Others(O)` are `unmapped`.
- `backend.condition_mode`: `text_grounded` (default; options no chunk mentions
  stay `Not_Mentioned`, every condition records its source chunk) or
  `hybrid_zsfill` (control; `Not_Mentioned` options filled from Osler's
  zero-shot readout, marked `condition_source = "osler_zeroshot_readout"`).
  See [QUERY_GENERATION_GUIDE.md](QUERY_GENERATION_GUIDE.md).

## Runtime and external assets

- Python 3.11
- PyTorch 2.6.0 with CUDA 12.4
- Transformers 5.16.1
- Report Decompose is CPU-only; Query Generation requires an NVIDIA GPU
  (measured peak 11.2 GB on an RTX 4090).

External files are not committed or copied into the image:

```text
reference/person_a/
├── checkpoint/
│   ├── Osler-4B/                      # complete materialized model directory (frozen backbone)
│   └── chunkwise_condition_head/
│       ├── head.safetensors           # 3 seed heads, ensembled by mean softmax
│       └── head_config.json           # option/condition order, mention threshold, supported classes
└── template_ref/
    ├── DxStructuredCandidates_integrated.json
    ├── Histologic_Type_mappingTable.json   # report-parser mapping only
    ├── normal_typeLevel_default.json       # Normal(N) typeLevel entry only
    └── visual_attribute_template_v1.2.1.json
```

`external-assets.yaml` declares six fixed single-file assets and the Query
Generation model tree. Model metadata is versioned with the code; weights remain
external. The Query Generation loader verifies the fixed model tree before
calling `from_pretrained(local_path, local_files_only=True)`.

Mount the sibling `reference/` directory read-only at `/reference` and `run/`
read-write at `/run`. Prepared local inference needs neither an HF token nor
an HF cache layout or network. There is no online fallback. Docker also sets
`HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

Model integrity is always enforced, including when synthetic single-file
assets use `record_only`. Missing/extra files, size/digest mismatches, wrong
model identity/revision, or paths escaping the model root stop inference.
Expected manifests are read afresh; runtime never regenerates its baseline.
D records the rule algorithm and candidate reference; model-invoked G records
verified identity, revision, manifest SHA and tree SHA.

The trusted Osler-4B manifest is versioned in `model-manifests/`. Deployments
must materialize the pinned Osler-4B directory before Query Generation.
Missing files fail closed; Report Decompose and public examples remain model-free.
See [LOCAL_MODELS.md](LOCAL_MODELS.md) for preparation and source attestation.

## CLI

Run from the repository root.

Normalize hospital tables to CaseList:

```bash
python -m components.person_a.prepare_case_list \
  --input ../run/input/B_report_tables.json \
  --output ../run/input/pipeline/cases.json \
  --config components/person_a/configs/report_decompose.default.json
```

The orchestrator must split this batch into one-case CaseList files before
calling `report_decompose`.

Create D for one case:

```bash
python -m components.person_a.report_decompose \
  --input ../run/input/pipeline/case-001.json \
  --output ../run/output/work/D_dx_pairs.json \
  --config components/person_a/configs/report_decompose.default.json
```

Create G from D and F:

```bash
python -m components.person_a.query_generation \
  --input ../run/output/work/D_dx_pairs.json \
  --input ../run/output/work/F_chunks.json \
  --output ../run/output/work/G_queries.json \
  --config components/person_a/configs/query_generation.production.json
```

There is no condition-reference fallback for supported classes: missing model
assets, a head/template option mismatch, or unavailable GPU execution fails
closed. A supported class whose DxPair has no F chunks gets all options
`Not_Mentioned` (`condition_source = "no_chunks"`).

## Docker

Build from the repository root:

```bash
docker build \
  -f components/person_a/Dockerfile \
  -t wlw/person-a:0.11.2-lab25-production .
```

The default image entrypoint is `report_decompose`:

```bash
docker run --rm --network none \
  -v "$(pwd)/../reference:/reference:ro" \
  -v "$(pwd)/../run:/run" \
  wlw/person-a:0.11.2-lab25-production \
  --input /run/input/pipeline/case-001.json \
  --output /run/output/work/D_dx_pairs.json \
  --config /app/components/person_a/configs/report_decompose.default.json
```

See `REPORT_DECOMPOSE_GUIDE.md` for Excel/WSI mounts and
`QUERY_GENERATION_GUIDE.md` for the Query Generation Docker command.

## Validation

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover \
  -s components/person_a/tests -v
docker compose -f integration/compose.yaml config --quiet
```

The CLI exits non-zero and does not write a partial artifact when input schema,
case identity, external assets, or output schema validation fails.
Reports without Histologic Type are valid and do not emit that DxItem.
