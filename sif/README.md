# WLW Singularity / Apptainer deployment

This directory contains the five WLW SIF images and the scripts used to build,
probe, and launch them. The SIF files contain code and runtime dependencies only.
Models, checkpoints, restricted literature, WSI files, outputs, and caches remain
outside every image.

## Required HPC layout

Keep the repository, `reference`, and `run` as siblings. The SIF files may stay
inside the repository:

```text
wlw-hpc/
├── WLW_GPintegrate/
│   ├── pipeline/run_pipeline_SIF.py
│   └── sif/
│       ├── wlw-person-a_0.10.0.sif
│       ├── wlw-person-b_0.5.0.sif
│       ├── wlw-person-c_0.5.0.sif
│       ├── wlw-person-d_0.4.0.sif
│       └── wlw-person-e_1.2.0.sif
├── reference/                 # mounted /reference:ro
│   ├── person_a/
│   ├── person_b/
│   ├── person_c/
│   ├── person_d/
│   └── person_e/
└── run/                       # mounted /run:rw
    ├── input/pipeline/
    ├── output/
    ├── cache/
    └── logs/
```

The same `reference` tree is shared by all five images; do not make one copy per
SIF. Runtime code resolves the sibling tree to `/reference`. Person A, B, C, and
D enforce their declared hashes while loading or through their supplied verifier.
Person E's transfer must be checked against `external-assets.yaml` before the GPU
run; its current loader validates structure and compatibility but does not
recompute the aggregate tree hash. The images have no online model fallback.

### Transferring external assets

Use access-controlled HPC storage. Start from a restrictive umask and preserve
file names, symlinks, mtimes, and directory structure:

```bash
umask 077
mkdir -p /work/<user>/wlw-hpc/{reference,run}
rsync -a --partial --info=progress2 \
  /local/lab_24/reference/ \
  <user>@nano4.nchc.org.tw:/work/<user>/wlw-hpc/reference/
rsync -a --partial --info=progress2 \
  /local/lab_24/run/input/ \
  <user>@nano4.nchc.org.tw:/work/<user>/wlw-hpc/run/input/
rsync -a --partial --info=progress2 \
  /local/lab_24/WLW_GPintegrate/sif/ \
  <user>@nano4.nchc.org.tw:/work/<user>/wlw-hpc/WLW_GPintegrate/sif/

ssh <user>@nano4.nchc.org.tw \
  'cd /work/<user>/wlw-hpc/WLW_GPintegrate/sif && sha256sum --check SHA256SUMS'
```

Do not place Hugging Face tokens, passwords, WHO subscription credentials, or
patient data in the SIF directory. In particular:

- Person A expects the pinned Gemma tree, soft prompt, and templates under
  `reference/person_a/`.
- Person B expects the MedEmbed tree, knowledge-base index, and restricted WHO
  corpus snapshot under `reference/person_b/`.
- Person C expects the SEGNET checkpoint under `reference/person_c/checkpoint/segnet/`.
- Person D expects PLIP, gated CONCH, prompts, label map, and restricted WHO
  few-shot images under `reference/person_d/`.
- Person E expects gated MedGemma, CLEE prefix checkpoint, and embedding catalog
  under `reference/person_e/`.

The authoritative names, revisions, sizes, hashes, and access policies are the
five `components/person_*/external-assets.yaml` files. Copying the tree does not
grant redistribution rights; keep it within the approved research access group.

Prefer storing WSI inputs below `run/`. If a CaseList uses an absolute WSI path
outside `run/`, the SIF runner explicitly bind-mounts its parent directory
read-only at a deterministic `/external_wsi/<hash>` path and rewrites only the
materialized per-case input.

## Build

The build script first makes Docker images from the current Git commit and then
converts them sequentially with the pinned official Apptainer 1.4.3 OCI image.
Only one temporary Docker archive is retained at a time.

```bash
./sif/build_sif.sh
```

Useful controls:

```bash
# Convert already prepared source tags without rebuilding Docker images.
WLW_BUILD_DOCKER_IMAGES=0 ./sif/build_sif.sh

# Select output / temporary storage and explicitly allow replacement.
WLW_SIF_DIR=/large/work/sif \
WLW_SIF_TMPDIR=/large/scratch \
WLW_SIF_OVERWRITE=1 \
./sif/build_sif.sh
```

`SHA256SUMS` identifies the delivered SIF bytes. `BUILD_MANIFEST.tsv` maps each
SIF to its Git commit and exact Docker image ID. Rebuilding a SIF from identical
Docker layers is not expected to reproduce identical SIF bytes because SIF build
metadata includes a timestamp; preserve the delivered checksum.

## GPU-node probe

Run this inside an allocated GPU compute node, after loading the site module:

```bash
module purge
module load singularity/4.3.7
(cd sif && sha256sum --check SHA256SUMS)
bash sif/probe_nano4_gpu.sh sif/wlw-person-d_0.4.0.sif \
  |& tee nano4-wlw-sif-gpu-probe.log
```

Person D is the strictest driver check because its runtime uses CUDA 12.8 and
requires an NVIDIA R570-or-newer driver. The probe must report a visible GPU and
`"cuda_available": true` before production submission.

Run production data and caches from `/work` or another capacious project
filesystem. The observed Nano4 `/home` deployment had only 9.8 GB free after
staging the images, which is not an acceptable output/cache budget. The
`work:/misaka13` quota was subsequently verified to have about 958 GB of quota
headroom.

## Run

The dedicated HPC entry point defaults to the SIF executor:

If `A_literature.json` has not been prepared yet, create it once with Person B:

```bash
singularity exec --cleanenv --no-home \
  --bind "$(realpath ../reference):/reference:ro" \
  --bind "$(realpath ../run):/run:rw" \
  sif/wlw-person-b_0.5.0.sif \
  python -m components.person_b.prepare_literature \
    --source /reference/person_b/rag_database \
    --output /run/input/pipeline/A_literature.json \
    --config /app/components/person_b/configs/prepare_literature.rag_database.json
```

Then run all six case stages:

```bash
module load singularity/4.3.7
python pipeline/run_pipeline_SIF.py \
  --profile production \
  --case-list ../run/input/pipeline/cases.json \
  --literature ../run/input/pipeline/A_literature.json \
  --artifacts ../run/output/pipeline
```

Or submit the provided Slurm template after replacing account and partition:

```bash
export WLW_PROJECT_ROOT=/work/<user>/wlw-hpc/WLW_GPintegrate
sbatch sif/run_pipeline.slurm.example --case-id S1202317
```

For the Nano4 deployment verified in this project, submit a unique validation
output directory and use the structured report already present in `cases.json`:

```bash
export WLW_PROJECT_ROOT=/work/misaka13/WLW/WLW_GPintegrate
export WLW_ARTIFACTS=/work/misaka13/WLW/run/output/sif-validation/1003691
sbatch --account=<nano4-account> --partition=<nano4-gpu-partition> \
  sif/run_pipeline.slurm.example \
  --case-id 1003691 \
  --has-structured-report
```

The batch script verifies the five SIF checksums and all Person D pinned assets
before starting the production stages. `WLW_ARTIFACTS` prevents the validation
run from overwriting an existing production output tree.

Runtime selection and image paths can be overridden without editing code:

```bash
export WLW_SIF_RUNTIME=singularity
export WLW_SIF_DIR=/work/<user>/wlw-images
export WLW_SIF_PERSON_D=/another/path/person-d.sif
```

The corresponding per-image variables are `WLW_SIF_PERSON_A` through
`WLW_SIF_PERSON_E`. The runner uses `--cleanenv`, `--no-home`, `--nv` for GPU
stages, `/reference:ro`, `/run:rw`, explicit Python modules, and offline model
environment variables. With no override it prefers a loaded `singularity`
executable, then falls back to `apptainer`. Set `WLW_SIF_NETWORK_NONE=1` only
after the site confirms that unprivileged network namespaces are enabled; local
model access is offline regardless of this optional network namespace.

See `VALIDATION.md` for the exact local acceptance evidence and the GPU checks
that remain pending on Nano4.
