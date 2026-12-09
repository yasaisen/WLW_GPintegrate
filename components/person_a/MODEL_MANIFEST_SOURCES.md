# Provenance of fixed model manifests

These files contain integrity metadata only. Weights, tokenizer bytes,
research reference content, credentials and patient data are not included.

## Osler-4B

- Model: `abhinand/Osler-4B` (Qwen3.5-4B architecture, Apache-2.0).
- Revision: `d084b5cae41858251933eaad2f3db50bda2b2b40`.
- Source: the pinned Hugging Face snapshot already used for the lab_25
  experiments; every file was hard-linked into
  `reference/person_a/checkpoint/Osler-4B/` and hashed with
  `components.person_a.hf_snapshot_manifest.model_tree_files`.
- Versioned manifest SHA-256:
  `28de6f86da7bab44d0207f9ed1594d875dee14e497268e57102a04651b639bee`.
- 27 files.

## Runtime trust boundary

`external-assets.yaml` pins the expected manifest SHA-256. `.gitattributes`
keeps versioned manifest bytes stable across checkouts. Runtime checks that
digest before parsing metadata, checks original model identity and revision,
and verifies the exact local file set, sizes and SHA-256 values before loading.
The same trusted metadata is used regardless of host filesystem paths.

Preparation and deployment are separate: possession of a manifest does not
mean the weights have been delivered or a model inference has passed.
Use the actual materialization check and acceptance evidence to establish those
results. Licenses and model access must be satisfied in the download environment;
runtime does not accept terms, acquire tokens, or regenerate expected manifests.
