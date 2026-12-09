# Fixed local models (Person A 0.11.0)

Production reads complete, self-contained model directories from read-only
`reference/person_a/checkpoint/`. It does not reconstruct an HF cache, download
weights, or use a token at inference time.

| Model ID | Pinned revision | Model directory below `reference/person_a/checkpoint/` | Delivery |
|---|---|---|---|
| `abhinand/Osler-4B` | `d084b5cae41858251933eaad2f3db50bda2b2b40` | `Osler-4B/` | Fixed 27-file manifest supplied |

The trained condition head (`chunkwise_condition_head/head.safetensors` and
`head_config.json`) sits next to this directory and is verified as two
single-file assets. Report Decompose is rule-based and has no model dependency.

## Preparation (before deployment)

1. Obtain the exact pinned revision in an authorized environment under the
   model's license. A download token, when necessary, belongs only to this
   preparation step. Do not publish weights or credentials in Git or an image.
2. Materialize the complete required snapshot into the directory above. Copy
   (or hard-link) file bytes rather than symlinks into an HF blob store. The
   Osler-4B export holds 27 files (two safetensors shards, `readout.safetensors`,
   tokenizer/config files, `decision_config.json`, and the `source/` protocol
   reference); see `model-manifests/Osler-4B-d084b5c.snapshot.json`.
3. Verify against the trusted, pre-established manifest. Keep tree metadata
   in the component and model bytes outside it. Do not add download/cache
   metadata or extra files to the model directory.

The Osler-4B manifest was generated in lab_25 from the pinned HF snapshot
directory (hard-linked into `reference/person_a/checkpoint/Osler-4B/`); its
SHA-256 is `28de6f86da7bab44d0207f9ed1594d875dee14e497268e57102a04651b639bee`.

The network-enabled preparation CLI uses the shipped expected manifests and
keeps its download staging/cache under sibling `run/`:

```powershell
# Supply an authorized HF_TOKEN in the preparation process environment.
python -m components.person_a.prepare_local_models --asset osler-condition-backbone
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
  --model-path ../reference/person_a/checkpoint/Osler-4B \
  --model-id abhinand/Osler-4B \
  --revision d084b5cae41858251933eaad2f3db50bda2b2b40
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

- G: `payload.reference_versions.chunkwise_condition_generation.model_integrity`.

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
and the token-free local-only verification path.
Symlink creation tests skip explicitly on Windows accounts lacking the OS
privilege; run them on Linux for complete coverage. Mock tests do not establish
real model inference; report real GPU/offline checks separately.

## Acceptance

Real-model acceptance for 0.11.0 was run in lab_25: the Docker image was
executed with `/reference:ro` and `--network none` on the lab_24 Exp-4 cases,
and its G was compared option by option with the lab_25 reference outputs.
