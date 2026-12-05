# Fixed local models (Person A 0.10.0)

Production reads complete, self-contained model directories from read-only
`reference/person_a/checkpoint/`. It does not reconstruct an HF cache, download
weights, or use a token at inference time.

| Model ID | Pinned revision | Model directory below `reference/person_a/checkpoint/` | Delivery |
|---|---|---|---|
| `google/gemma-3-1b-it` | `dcc83ea841ab6100d6b47a070329e1ba4cf78752` | `gemma-3-1b-it/` | Fixed seven-file manifest supplied |

The soft-prompt `.pt` remains alongside this directory. The path above is the
canonical layout used by Query Generation and `external-assets.yaml`. Report
Decompose is rule-based and has no model dependency.

## Preparation (before deployment)

1. Obtain the exact pinned revision in an authorized environment under the
   model's license. A download token, when necessary, belongs only to this
   preparation step. Do not publish weights or credentials in Git or an image.
2. Materialize the complete required snapshot into the directory above. Copy
   file bytes rather than links to an HF blob store. The Gemma export contains
   `added_tokens.json`, `config.json`, `generation_config.json`,
   `model.safetensors`, `special_tokens_map.json`, `tokenizer.json`, and
   `tokenizer_config.json` (2,034,354,586 bytes total).
3. Verify against the trusted, pre-established manifest. Keep tree metadata
   in the component and model bytes outside it. Do not add download/cache
   metadata or extra files to the model directory.

The Gemma metadata originated in the handoff manifest with SHA-256
`60568de4fdcf4c2e3e294141be14d4ba1ef459e09646a2b2b97ce8019280d7bf`.
Only CRLF line endings were normalized to LF for portable Git checkouts;
`.gitattributes` fixes LF for these metadata files. The committed manifest SHA-256
is `0925391b778e16eed1025e8c8581905f4c51a62022e49337aef4dcad2056d0b0`.
Its file sizes/hashes, model ID, and revision are unchanged. No model content
was used to generate a new runtime baseline.

The network-enabled preparation CLI uses the shipped expected manifests and
keeps its download staging/cache under sibling `run/`:

```powershell
# Supply an authorized HF_TOKEN in the preparation process environment.
python -m components.person_a.prepare_local_models --asset gemma-query-generator
```

This command deliberately enables Hub access only for preparation. It never
accepts license terms, generates tokens or changes the expected manifest. It
reuses matching files, rejects changed existing/downloaded files, materializes
only the declared file bytes, and runs the production verifier at completion.
Runtime loaders never invoke it. If downloading manually, preserve the same
declared paths and run the production verification command afterwards.

## Verification without loading the model

Run from the repository root; no Transformers/GPU is required:

```bash
python -m components.person_a.local_model_integrity \
  --model-path ../reference/person_a/checkpoint/gemma-3-1b-it \
  --model-id google/gemma-3-1b-it \
  --revision dcc83ea841ab6100d6b47a070329e1ba4cf78752
```

Verification first checks the asset's declared path, source and pinned revision,
then checks the trusted manifest's SHA-256, identity, schema and safe relative
paths. It checks exact file membership, size and SHA-256 for every file.
Missing/extra/modified files, malformed/changed manifests and escapes fail
non-zero. Contained file symlinks are checked; external or broken symlinks and
directory symlinks are rejected. External junction targets are also rejected
by resolved-path containment. Manifest reads are not cached.

The Query Generation model loader runs this same check before `from_pretrained`, then
pass only the local directory with `local_files_only=True`. There is no model
`record_only` bypass and no online-ID fallback. Use read-only mounts so model
files cannot change between verification and loading.

## Docker and provenance

The existing commands in the two operation guides use `/reference:ro`,
`--network none`, and no token file. Docker additionally sets
`HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`; framework caches, if any, remain
under `/run`, outside the image and model tree.

Successful model use records `model_id`, `model_revision`, logical `model_path`,
manifest name/SHA-256, canonical `tree_sha256`, file count/total bytes,
`integrity_verified: true`, and `local_files_only: true` in:

- G: `payload.reference_versions.learnable_query_generation.model_integrity`.

Rule-based D records no model verification. Failure does not produce a partial
D/G. The D/G schema and Query Generation ranking policy are unchanged.

## Regression tests

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s components/person_a/tests -v
docker compose -f integration/compose.yaml config --quiet
```

Synthetic tests cover relocated local directories, missing/extra files, size
and same-size digest tampering, revision/identity mismatch, trusted manifest
mismatch, unsafe paths, symlink escape, same-process manifest refresh,
token-free local-only loaders and retained soft-prompt compatibility checks.
Symlink creation tests skip explicitly on Windows accounts lacking the OS
privilege; run them on Linux for complete coverage. Mock tests do not establish
real model inference; report real GPU/offline checks separately.

## Reproducible acceptance

From the repository root in an ordinary user PowerShell with Docker access:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File components/person_a/validate_local_delivery.ps1 -PrepareModels
```

With `-PrepareModels`, the script prepares missing pinned model files using the
existing authorized `HF_TOKEN` in `integration/.env`. Only those preparation
containers have network access and a writable reference mount; the token is
never passed to inference. Omit the switch when models are already prepared.

The script makes a clean image build, executes root and canonical CLI tests in
Linux against an isolated writable copy of the five Person A assets and the two
small Person E fixture JSONs required by the full repository suite, then invokes
rule-based D and real Gemma using `/reference:ro`, `--network none`, and no token
file. It checks schema-valid D/G and their provenance. Logs, outputs
and `acceptance-summary.json` go under sibling `run/output/`. Failure is non-zero
and is recorded as failed, including missing Docker permission or missing assets.

The model smoke test uses a synthetic case and five
`Atypical Ductal Hyperplasia(ADH)` chunks from the mounted,
SHA-verified reference vocabulary. Restricted source text is written only to
`run/`; it is never committed. F uses explicitly synthetic retrieval metadata and
whitespace token counts. This establishes model execution, not retrieval quality
or generalization accuracy. Public generic F fixtures are for contract checks;
model-generated malformed JSON is rejected rather than repaired.

### Reusing a previously built environment

After Python/config changes, use `-CachedBuild` to rebuild the image while reusing
unchanged dependency layers. Use `-SkipBuild` only when the runtime bytes have not
changed. The harness compares SHA-256 of image Python/config/schema/manifest files
with the checkout before running tests, so a stale image fails immediately.
The default still uses `--no-cache`; cached builds are recorded separately and
are not reported as a new clean build.
