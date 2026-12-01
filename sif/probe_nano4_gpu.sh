#!/usr/bin/env bash
set -uo pipefail

run_probe() {
  printf '\n===== %s =====\n' "$1"
  shift
  "$@" 2>&1
  printf '[exit=%s]\n' "$?"
}

runtime=""
if command -v singularity >/dev/null 2>&1; then
  runtime="$(command -v singularity)"
elif command -v apptainer >/dev/null 2>&1; then
  runtime="$(command -v apptainer)"
fi

run_probe timestamp date --iso-8601=seconds
run_probe identity id
run_probe hostname hostname
run_probe kernel uname -a
run_probe os-release cat /etc/os-release
run_probe runtime-paths sh -c 'command -v apptainer; command -v singularity; true'
if [[ -n "$runtime" ]]; then
  run_probe runtime-version "$runtime" --version
fi
run_probe nvidia-smi nvidia-smi
run_probe gpu-devices sh -c 'ls -l /dev/nvidia* 2>&1 || true'
run_probe user-namespaces sh -c 'cat /proc/sys/user/max_user_namespaces 2>&1 || true'
run_probe fuse-libraries sh -c "ldconfig -p 2>/dev/null | grep -E 'libfuse|fuse2fs' || true"
run_probe filesystems sh -c "grep -E 'fuse|squashfs|overlay' /proc/filesystems || true"
run_probe shared-memory df -h /dev/shm
run_probe work-storage df -h "${PWD}"
run_probe slurm-environment sh -c 'env | grep -E "^(SLURM_JOB_ID|SLURM_JOB_NODELIST|SLURM_JOB_PARTITION|CUDA_VISIBLE_DEVICES)=" | sort || true'

if [[ $# -gt 0 ]]; then
  image="$(readlink -f "$1")"
  if [[ -z "$runtime" ]]; then
    echo "No singularity/apptainer runtime is available; cannot test $image" >&2
    exit 1
  fi
  if [[ ! -f "$image" ]]; then
    echo "SIF does not exist: $image" >&2
    exit 1
  fi
  run_probe sif-inspect "$runtime" inspect "$image"
  run_probe sif-python "$runtime" exec --cleanenv --no-home "$image" python --version
  run_probe sif-gpu "$runtime" exec --cleanenv --no-home --nv "$image" python -c \
    'import json, torch; print(json.dumps({"torch": torch.__version__, "cuda_available": torch.cuda.is_available(), "cuda_runtime": torch.version.cuda, "device_count": torch.cuda.device_count(), "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}, sort_keys=True))'
fi
