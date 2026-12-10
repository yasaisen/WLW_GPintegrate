# Query Generation

## Contract

```text
D.DxPairs@2.0 + F.Chunks@2.0
              └─ query_generation.py
                    └─ G.VisualAttributeQueries@2.0
```

D and F must share `case_id`. F chunks are joined to a diagnosis by
`dx_pair_id`. G preserves D and adds `visualAttrQueries` to each DxItem.

## Backends

- `example`: deterministic public contract fixture.
- `chunkwise_condition_classifier` (production): frozen Osler-4B backbone plus a
  thin trained head, developed and evaluated in `research_main_v3/lab_25`.

### How conditions are produced

1. Every F chunk of the DxPair is encoded **independently**: one forward pass of
   Osler-4B (noncausal attention, Osler's joint multi-question protocol) whose
   prompt holds the chunk (`Literature`, `Section`, text) followed by one
   question per template option (138 options, six answer codes each).
2. The last hidden state at each option's readout marker goes through the head
   (3 seeds, mean softmax), giving probabilities over `Must_True`,
   `Must_False`, `High_Possibly_True`, `Low_Possibly_True`, `Negligible` and
   `Not_Mentioned`.
3. Per option, the chunk with the highest P(mentioned) = 1 − P(Not_Mentioned)
   supplies the condition if P(mentioned) ≥ the mention threshold (`"val"` =
   the validation-tuned value stored in `head_config.json`, 0.75); otherwise the
   option stays `Not_Mentioned`.

Because chunks are processed one at a time, **any number of chunks works**;
there is no `required_chunk_count`. `--chunk_num` in the runners only changes
Person B's retrieval.

`Not_Mentioned` means the retrieved text does not say; `Must_False` means the
text explicitly negates the option (it should not appear).

### Routing by Histologic Type

| DxResultCls | G conditions | `criteria_status` |
|---|---|---|
| Head `supported_classes`: IC, DCIS, ADH, FEA, UDH, PB | chunkwise classifier over all F chunks | `mapped` |
| supported class with 0 F chunks | all `Not_Mentioned`, `condition_source = "no_chunks"` | `mapped` |
| `Normal(N)` | copied from `normal_typeLevel_default.json` (typeLevel Normal entry) | `mapped` |
| anything else (e.g. `Others(O)`) | none | `unmapped` |

`Normal(N)` has no literature retrieval; its typeLevel default is the only
condition reference used at inference and is labeled
`condition_source = "typeLevel_default"`.

### condition_mode

| value | meaning |
|---|---|
| `text_grounded` (default) | only conditions stated by a chunk; every condition records its source chunk |
| `hybrid_zsfill` (control) | `text_grounded`, then each `Not_Mentioned` option is filled from Osler's zero-shot readout (`condition_source = "osler_zeroshot_readout"`): a model prior, not text evidence |

Set it in `configs/query_generation.production.json` (`backend.condition_mode`).

### Provenance

`payload.reference_versions.chunkwise_condition_generation` records model and
head integrity, the threshold, `selected_chunks_by_dx_pair`, and for every
option `option_provenance_by_dx_pair[dx_pair_id].options["Group|Feature|Option"]`:
`condition`, `condition_source`, `source_chunk_id`, `source_retrieval_rank`,
`p_mentioned_max`, `p_condition` and the head's `chunk_probs`.

## Required external files

```text
reference/person_a/
├── checkpoint/
│   ├── Osler-4B/                      # all files from the pinned tree manifest
│   └── chunkwise_condition_head/
│       ├── head.safetensors
│       └── head_config.json
└── template_ref/
    ├── normal_typeLevel_default.json
    └── visual_attribute_template_v1.2.1.json
```

Mount `reference/` at `/reference:ro`. Identity `abhinand/Osler-4B`, revision
`d084b5cae41858251933eaad2f3db50bda2b2b40`. The loader checks the fixed tree
manifest and every model file before local-only loading, and checks the head
files by SHA-256 (`external-assets.yaml`). The head's `option_keys` must equal
the template's option order, and its backbone revision must equal the config's.

Person B provides schema-valid F chunks with `dx_pair_id`, `chunk_id`,
`retrieval_rank` and `text`; `literature_title` and `section_title` are used in
the prompt. A duplicate `chunk_id`, a duplicate rank within one DxPair, or a
chunk whose `dx_pair_id` is absent from D is rejected.

## Run without Docker

```bash
python -m components.person_a.query_generation \
  --input ../run/output/work/D_dx_pairs.json \
  --input ../run/output/work/F_chunks.json \
  --output ../run/output/work/G_queries.json \
  --config components/person_a/configs/query_generation.production.json
```

## Run with Docker

The image defaults to Report Decompose, so Query Generation overrides the
entrypoint:

```bash
docker run --rm --gpus all --network none \
  -v "$(pwd)/../reference:/reference:ro" \
  -v "$(pwd)/../run:/run" \
  --entrypoint python \
  wlw/person-a:0.11.2-lab25-production \
  -m components.person_a.query_generation \
  --input /run/output/work/D_dx_pairs.json \
  --input /run/output/work/F_chunks.json \
  --output /run/output/work/G_queries.json \
  --config /app/components/person_a/configs/query_generation.production.json
```

Query Generation uses one GPU. Measured on an RTX 4090: peak 11.2 GB; about 18 s
per case with 3 chunks and 26 s with 7, including model load.

## Acceptance checks

- Local model files match the fixed tree manifest before any Transformers load;
  head files match their declared SHA-256.
- D and F pass their schemas and share `case_id`.
- F has unique chunk IDs and unique retrieval ranks per DxPair, with no foreign
  `dx_pair_id` values.
- Query `dx_pair_id` and `chunk_ids` identify the actual inputs used.
- Every canonical visual option receives exactly one legal condition with
  recorded provenance.
- G passes `G_visual_attribute_queries.schema.json` and preserves D metadata.
- Missing assets or model/GPU failures exit non-zero and do not leave a partial G.
