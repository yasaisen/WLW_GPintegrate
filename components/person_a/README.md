# Person A: Report Decompose and Query Generation

Component version: `0.10.0`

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
  `lab_19/metadata/analysis/report_decomposer.py`; Report Decompose never calls
  MedGemma or another language model.
- Normalize Histologic Type to `Normal(N)`, `Pathological Benign(PB)`,
  `Usual Ductal Hyperplasia(UDH)`, `Flat Epithelial Atypia(FEA)`,
  `Atypical Ductal Hyperplasia(ADH)`, `Ductal Carcinoma in Situ(DCIS)`,
  `Invasive Carcinoma(IC)`, or `Others(O)`; keep other diagnostic items as
  free text.
- Preserve case, block, stain, WSI identity, and WSI filepath in D.
- Generate G from D and Person B's F chunks using Gemma plus the mounted
  soft-prompt checkpoint. The inference template contains no subtype conditions;
  every G condition is supplied by model generation.

## Runtime and external assets

- Python 3.11
- PyTorch 2.6.0 with CUDA 12.4
- Transformers 5.16.1, Accelerate 1.14.0, bitsandbytes 0.50.1
- Report Decompose is CPU-only; an NVIDIA GPU is required by the learnable
  Query Generation backend.

External files are not committed or copied into the image:

```text
reference/person_a/
├── checkpoint/
│   ├── gemma-3-1b-it/                 # complete materialized model directory
│   └── soft_prompt_stage2_64SP_50epoch_chunk_option_conditions_retrieval_mixed_best.pt
└── template_ref/
    ├── DxStructuredCandidates_integrated.json
    ├── Histologic_Type_mappingTable.json
    ├── visual_attribute_template_v1.2.1.json
    └── query_generation_smoke_evidence.json
```

`external-assets.yaml` declares five fixed single-file assets and the Query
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

The trusted Gemma manifest is versioned in `model-manifests/`. Deployments must
materialize the authorized pinned Gemma directory before Query Generation.
Missing files fail closed; Report Decompose and public examples remain model-free.
See [LOCAL_MODELS.md](LOCAL_MODELS.md) for preparation, source attestation, and
`validate_local_delivery.ps1` for reproducible clean-build/offline acceptance.

The checked-in learnable profile caps GPU placement at `1200MiB` and allows
`12GiB` CPU offload. Plan at least 16 GB host RAM including overhead; this is a
planning budget, not a measured minimum. The 4 GB GPU placement profile is not
a certified minimum for Query Generation. GPU inference is required by the
learnable Query Generation config; Report Decompose does not require a GPU.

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
  --config components/person_a/configs/query_generation.learnable.json
```

There is no condition-reference backend or fallback. Schema differences are
normalized against the condition-free template: unexpected nodes are dropped,
and missing, wrong-type, or illegal canonical conditions become
`Not_Mentioned`, with the repairs recorded in G provenance. Missing model
assets, unparseable generation, or unavailable GPU execution still fails
closed instead of substituting pre-authored diagnostic conditions.

## Docker

Build from the repository root:

```bash
docker build \
  -f components/person_a/Dockerfile \
  -t wlw/person-a:0.10.0 .
```

The default image entrypoint is `report_decompose`:

```bash
docker run --rm --network none \
  -v "$(pwd)/../reference:/reference:ro" \
  -v "$(pwd)/../run:/run" \
  wlw/person-a:0.10.0 \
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
