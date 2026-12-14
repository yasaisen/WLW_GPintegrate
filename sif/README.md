# WLW Singularity / Apptainer deployment

This directory contains the scripts used to build, probe, and launch the five
WLW SIF images (Person A–E). `build_sif.sh` builds all five; `build_sif_onlyE.sh`
builds only the Person E (CLEE) image. The closing configuration runs stages D–H
locally with Docker and only CLEE on HPC, so the delivered image here is
`wlw-person-e_1.2.2.sif` (see `SHA256SUMS` and `BUILD_MANIFEST.tsv`), which produced the closing
results. The runners now expect `wlw-person-e_1.3.0.sif` (adds opt-in dynamic DxResult anchors);
build it with `build_sif_onlyE.sh` before the next HPC run; the other
four are built with `build_sif.sh` only when the full pipeline is run on HPC. The SIF files contain code and runtime dependencies only.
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
│       ├── wlw-person-a_0.11.2.sif
│       ├── wlw-person-b_0.5.1.sif
│       ├── wlw-person-c_0.5.0.sif
│       ├── wlw-person-d_2.4.0.sif
│       └── wlw-person-e_1.3.0.sif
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

WSI datasets may live elsewhere. `cases.json` stores only paths relative to the
dataset root; every pipeline receives the site-specific root explicitly.  The
verified paths are `/media/yasaisen/NAS8/for_research/datasets` locally and
`/work/misaka13/datasets` on HPC.

```text
/work/misaka13/datasets/
└── BRACS/...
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

- Person A expects the pinned Osler-4B tree, the chunkwise condition head, and templates under
  `reference/person_a/`.
- Person B expects the MedEmbed tree, knowledge-base index, and restricted WHO
  corpus snapshot under `reference/person_b/`.
- Person C expects the SEGNET checkpoint under `reference/person_c/checkpoint/segnet/`.
- Person D expects the gated CONCH ViT-B/16 checkpoint, the visual-attribute
  prompts, and the matching null-option list under `reference/person_d/`
  (2.4.0 no longer uses PLIP or few-shot images).
- Person E expects gated MedGemma, CLEE prefix checkpoint, and embedding catalog
  under `reference/person_e/`.

The authoritative names, revisions, sizes, hashes, and access policies are the
five `components/person_*/external-assets.yaml` files. Copying the tree does not
grant redistribution rights; keep it within the approved research access group.

CaseList WSI paths must be relative to the required `--data-prefix-path` and
cannot escape it. The SIF runner resolves each path on the host, bind-mounts its
parent directory read-only at a deterministic `/external_wsi/<hash>` path, and
rewrites only the materialized per-case input. A CLEE handoff stores the source
directory relative to the prefix plus the original container target, so the
same H artifact remains usable when the HPC prefix differs from the local one.

## Build

The build script first makes Docker images from the current Git commit and then
converts them sequentially with the pinned official Apptainer 1.4.3 OCI image.
Only one temporary Docker archive is retained at a time.

```bash
./sif/build_sif.sh          # all five images
./sif/build_sif_onlyE.sh    # Person E (CLEE) only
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
bash sif/probe_nano4_gpu.sh sif/wlw-person-d_2.4.0.sif \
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
  sif/wlw-person-b_0.5.1.sif \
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
  --data-prefix-path /work/misaka13/datasets \
  --literature ../run/input/pipeline/A_literature.json \
  --artifacts ../run/output/pipeline
```

For a local run stopped after H with `--pass-to-hpc-clee`, resume only Person E
with the required forward limit of 500 and four-GPU pipeline parallelism:

```bash
python pipeline/run_Epipeline_SIF.py \
  --load-passing-result-path ../run/output/pipeline-for-hpc \
  --data-prefix-path /work/misaka13/datasets \
  --case-list ../run/input/pipeline/BRACStest-labeled-cases.json
```

`--case-list` (optional) restricts the run to the handed-off cases listed in a
CaseList JSON below `run/`; `--case-id` selects single cases, and `--resume`
continues the cases not yet recorded in `E_run_manifest.json` (intersected with
`--case-list` when both are given). `sif/run_Epipeline.slurm.example` wraps this
call for Slurm (four GPUs) and checks the Person E SIF checksum first.

The resume runner accepts only a checksummed `clee_handoff.json` explicitly
created by `--pass-to-hpc-clee`; it does not infer inputs from legacy result
directories.

Or submit the provided Slurm template after replacing account and partition:

```bash
export WLW_PROJECT_ROOT=/work/<user>/wlw-hpc/WLW_GPintegrate
export WLW_DATA_PREFIX_PATH=/work/misaka13/datasets
sbatch sif/run_pipeline.slurm.example --case-id S1202317
```

For the Nano4 deployment verified in this project, submit a unique validation
output directory and use the structured report already present in `cases.json`:

```bash
export WLW_PROJECT_ROOT=/work/misaka13/WLW/WLW_GPintegrate
export WLW_ARTIFACTS=/work/misaka13/WLW/run/output/sif-validation/1003691
export WLW_DATA_PREFIX_PATH=/work/misaka13/datasets
sbatch --account=<nano4-account> --partition=<nano4-gpu-partition> \
  sif/run_pipeline.slurm.example \
  --case-id 1003691 \
  --has-structured-report
```

The batch script verifies the SIF checksums listed in `SHA256SUMS` and the Person D
pinned assets (CONCH checkpoint, prompts, and null-option list) inside the
Person D image before starting the production stages. `WLW_ARTIFACTS` prevents the validation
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
