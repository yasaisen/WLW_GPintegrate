# WLW SIF validation record

Validation dates: 2026-11-30 through 2026-12-01 (Asia/Taipei)

Source Git commit: `645216527465f2b7bc48340e83e67dd2ee95e58a`

Builder: `ghcr.io/apptainer/apptainer:1.4.3` at OCI digest
`sha256:14f6545f9175f8dd68a096960504374455ae7e18cdb61d327cb13422d5c10354`.
The builder reported Apptainer 1.4.3 and generated native amd64 SIF images from
Docker archives. `BUILD_MANIFEST.tsv` records the exact source image IDs.

## Delivered images

| Image | Bytes | SHA-256 |
|---|---:|---|
| `wlw-person-a_0.10.0.sif` | 3,200,614,400 | `13657eabcd4198ddfe5f8415f13969499354de8697a38ab6c6ef92cc5de8c8b1` |
| `wlw-person-b_0.5.0.sif` | 3,196,796,928 | `98d894558397aea7edd047a2435604ae9753c8552c87632c5028d4f948c94101` |
| `wlw-person-c_0.5.0.sif` | 3,045,068,800 | `3305154ca0f1070487e09c66879b9ee524ba8c020ffcccbab1c1f31f99700164` |
| `wlw-person-d_0.4.0.sif` | 6,341,591,040 | `d55775d8777ab68ffbea97eb678e86081132c82373b77271a3f2112a2b19f49a` |
| `wlw-person-e_1.2.0.sif` | 4,310,953,984 | `ff208c3c291fc6921b48bf244aa15a74b3582d1c575ddb69ab9748d9f244b5df` |

`(cd sif && sha256sum --check SHA256SUMS)` passed for all five files after
conversion.
`apptainer inspect` passed for all five and reports amd64, Apptainer 1.4.3, and
`docker-archive` as the bootstrap source.

## Source and test evidence

- The files carried below `/app/contracts` and each `/app/components/person_*`
  were compared against the source tree file-by-file with SHA-256 before SIF
  conversion. There were no mismatches.
- Repository tests under the `MVLM_CLEE` environment: 121 passed, one existing
  Windows-only test skipped.
- The five SIF files were each mounted and started with Apptainer. Key package
  versions were imported from the SIF, not from the host:

| Person | Python | PyTorch | CUDA userspace | Other key versions |
|---|---|---|---|---|
| A | 3.11.16 | 2.6.0+cu124 | 12.4 | Transformers 5.16.1, Accelerate 1.14.0, bitsandbytes 0.50.1 |
| B | 3.12.15 | 2.6.0+cu124 | 12.4 | sentence-transformers 6.1.0, Transformers 5.17.0 |
| C | 3.10.16 | 2.6.0+cu118 | 11.8 | torchvision 0.21.0+cu118, OpenSlide 1.4.6 |
| D | 3.10.12 | 2.11.0+cu128 | 12.8 | torchvision 0.26.0+cu128, Transformers 4.57.6, timm 0.9.16 |
| E | 3.10.12 | 2.6.0+cu118 | 11.8 | Transformers 5.6.2, Accelerate 1.13.0, OpenSlide 1.4.6 |

- A complete SIF example pipeline ran all six stages in order with Person A used
  twice. One case completed, zero cases were skipped, all D-I artifacts passed
  their normal boundary validation, and `run_manifest.json` recorded
  `executor: sif` and the absolute SIF path for every execution.
- Person A's external Gemma tree verified against its trusted manifest: seven
  files, 2,034,354,586 bytes, pinned revision
  `dcc83ea841ab6100d6b47a070329e1ba4cf78752`.
- Person B completed a real CPU dense retrieval from the bound production WHO
  artifact, MedEmbed model, and knowledge-base index, producing three chunks.
- Person C's SEGNET checkpoint SHA-256 matched
  `b13895d5cf7ca919cb6b78e43931a5e9174f7305573964c3ed1ac5cea5b3e95b`.
- Person D's supplied verifier passed every PLIP/CONCH/support-file hash, both
  template hashes, the 557-file few-shot tree and layout, and mapping acceptance.
- Person E's three external-asset tree hashes matched `external-assets.yaml`
  when calculated as SHA-256 of sorted
  `<file-sha256><two spaces><relative-path><newline>` records. The trailing
  newline is required by the recorded values but is not explicit in the current
  prose description. The separately declared MedGemma shard, CLEE checkpoint,
  config, and embedding-manifest hashes also matched.

## Nano4 GPU probe

Observed on Slurm job 886565, node `25a-hgpn005`:

- RHEL 9.6, NVIDIA H200 with 143,771 MiB, driver 580.65.06, host CUDA 13.0.
- SingularityCE 4.3.7 was available from the module and system Apptainer 1.4.2
  was also present. The first probe selected Apptainer 1.4.2; the runner now
  prefers the explicitly loaded `singularity` command.
- FUSE2, FUSE3, SquashFS, and user namespaces were available.
- `/dev/shm` had 1,008 GB available.
- Person D's SIF inspected and started successfully; Python 3.10.12 and
  PyTorch 2.11.0+cu128 reported `cuda_available: true`, CUDA runtime 12.8,
  one visible device, and `NVIDIA H200`.
- The deployment was under a 100 GB `/home` filesystem with only 9.8 GB free.
  Production `run/` data and caches must be placed on `/work` or another
  filesystem with an explicit capacity budget.

Follow-up evidence reported on 2026-12-01:

- The Nano4 deployment root is
  `/work/misaka13/WLW/WLW_GPintegrate`, with the sibling `reference/` and
  `run/` trees expected below `/work/misaka13/WLW/`.
- `(cd sif && sha256sum --check SHA256SUMS)` passed for all five delivered SIF
  files on Nano4.
- All five SIF files started with SingularityCE 4.3.7 and `--nv` on an NVIDIA
  H100 NVL. Persons A and B reported PyTorch 2.6.0+cu124, Person C reported
  PyTorch 2.6.0+cu118, Person D reported PyTorch 2.11.0+cu128, and Person E
  reported PyTorch 2.6.0+cu118. Every image reported `cuda_available: true`
  and one visible H100 NVL.
- The `work:/misaka13` quota reported 691,291,320,320 bytes used of
  1,649,267,441,664 bytes (41%), leaving about 958 GB of quota headroom for the
  production deployment and artifacts.

## Nano4 production pipeline

Slurm job 895520 completed with state `COMPLETED`, exit code `0:0`, and elapsed
time 00:03:29 on an NVIDIA H200 using SingularityCE 4.3.7. The job repeated all
five SIF checksums and the complete Person D pinned-asset verification before
running production case `1003691` from the `/work` deployment.

The structured-report workflow completed one case and skipped zero cases. Its
contract-valid stages and elapsed times were:

| Stage | SIF | Seconds |
|---|---|---:|
| Person C `interest_pattern` | `wlw-person-c_0.5.0.sif` | 27.337 |
| Person B `knowledge_retrieval` | `wlw-person-b_0.5.0.sif` | 12.553 |
| Person A `query_generation` | `wlw-person-a_0.10.0.sif` | 43.871 |
| Person D `visual_filter` | `wlw-person-d_0.4.0.sif` | 97.086 |
| Person E `clee` | `wlw-person-e_1.2.0.sif` | 4.092 |

`run_manifest.json` records `profile: production`, `executor: sif`, the five
expected absolute SIF paths, case `1003691` under `completed_cases`, and an
empty `skipped_cases` array. The missing NVIDIA persistence-daemon socket and
Transformers slow-image-processor messages were non-fatal runtime warnings.

Person E's successful stage exit alone does not prove that its native model ran
a forward pass: an empty eligible-ROI set is intentionally a successful
`inference_skipped` result. The 4.092-second elapsed time makes the recorded
`clee_inference.execution_statuses` and event counts in `I_selected_rois.json`
necessary acceptance evidence.

Artifact inspection confirmed that case `1003691` followed that valid skipped
branch. Person C produced 152 ROIs; Person D selected zero of them. Person E
therefore recorded `skipped_no_eligible_rois`, zero evaluated/selected/rejected
ROIs, 152 `upstream_visual_filter_rejected` events, and no native traces. This
does not fail the pipeline, but it does not exercise the Person E native model.

The case artifacts were preserved with these SHA-256 values:

| Artifact | SHA-256 |
|---|---|
| `D_dx_pairs.json` | `4e028de9e28a79222f3257bfad54818d941914397d71cf546b765daaaaf14f63` |
| `E_rois.json` | `9d9fcde746d5990a8e44d8c47c6ba880dc652ab80a7d5a5bd4cf5330fa05c8fa` |
| `F_chunks.json` | `696092299e84a82b45b8e68332f693850226f389db79fa726706928ff6d0efab` |
| `G_queries.json` | `86f059896d4c7820994d16a7bad52c42bf8432a95b8eb5f67beb53b6ee79598b` |
| `H_matches.json` | `b2558a7973433208875dfe5f4e2efa8cdcbd8a80044fcfe6620456661aa85ec8` |
| `I_selected_rois.json` | `d81404fc594e385e4d9ff3b9bf8fbc0dbf65a6c024c675411444f36851fb9758` |

## Person E native GPU acceptance

A follow-up diverse-case Slurm run completed Person E native inference on three
real production cases:

| Case | Input/evaluated ROIs | Final selected | Final rejected | Native traces | KM2 layers |
|---|---:|---:|---:|---:|---:|
| `1411` (IC) | 142 | 1 | 141 | 142 | 5 |
| `1473` (DCIS) | 136 | 1 | 135 | 136 | 7 |
| `2007` (FEA) | 182 | 4 | 178 | 182 | 7 |

All three artifacts recorded `execution_statuses: [native_completed]`, no
skipped ROIs, and one native trace for every evaluated ROI. The KM2
`exact_1d_kmedoids_L1` selector completed every layer and terminated normally.
This proves that the Person E SIF loaded its external MedGemma weights, CLEE
prefix checkpoint, and embedding catalog and completed real Nano4 GPU forward
passes through the production adapter.

The other diverse cases exercised valid no-inference paths: `1412` and `1579`
recorded `not_invoked`, while `1821` recorded `skipped_no_eligible_rois` after
Person D selected no ROI.

SIF packaging, Nano4 runtime compatibility, external-asset mounting, the
production Singularity executor, all five production component executions, and
Person E native GPU inference are accepted. Scientific review of the selected
ROIs and comparison with a prior Docker result remain separate research-output
validation activities; they are not blockers for the SIF deployment.

Inside a GPU allocation, run:

```bash
module purge
module load singularity/4.3.7
(cd sif && sha256sum --check SHA256SUMS)
bash sif/probe_nano4_gpu.sh sif/wlw-person-d_0.4.0.sif \
  |& tee nano4-wlw-sif-gpu-probe.log
```

The runtime probe, contract-level production pipeline, and Person E model-level
GPU acceptance passed from the `/work` deployment.
