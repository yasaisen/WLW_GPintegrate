"""Run the WLW pipeline with one Singularity / Apptainer SIF per component.

This is the HPC entry point. It shares all orchestration and validation with
``pipeline.run_pipeline`` while replacing Docker commands with ``exec`` calls
against the five immutable SIF images.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts.paths import REFERENCE_ROOT, RUN_ROOT, resolve_run_path


SIF_IMAGES = {
    "report_decompose": ("WLW_SIF_PERSON_A", "wlw-person-a_0.11.0.sif"),
    "query_generation": ("WLW_SIF_PERSON_A", "wlw-person-a_0.11.0.sif"),
    "knowledge_retrieval": ("WLW_SIF_PERSON_B", "wlw-person-b_0.5.1.sif"),
    "interest_pattern": ("WLW_SIF_PERSON_C", "wlw-person-c_0.5.0.sif"),
    "visual_attribute_extraction": ("WLW_SIF_PERSON_D", "wlw-person-d_2.3.1.sif"),
    "visual_filter": ("WLW_SIF_PERSON_D", "wlw-person-d_2.3.1.sif"),
    "clee": ("WLW_SIF_PERSON_E", "wlw-person-e_1.2.0.sif"),
}

COMPONENT_MODULES = {
    "report_decompose": "components.person_a.report_decompose",
    "query_generation": "components.person_a.query_generation",
    "knowledge_retrieval": "components.person_b.knowledge_retrieval",
    "interest_pattern": "components.person_c.interest_pattern",
    "visual_attribute_extraction": "components.person_d.visual_attribute_extraction",
    "visual_filter": "components.person_d.matching_filter",
    "clee": "components.person_e.clee",
}

GPU_STAGES = {
    "query_generation",
    "knowledge_retrieval",
    "interest_pattern",
    "visual_attribute_extraction",
    "clee",
}


def _true_environment(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _runtime_path(runtime: str | None = None) -> str:
    requested = runtime or os.environ.get("WLW_SIF_RUNTIME")
    if requested:
        resolved = shutil.which(requested)
        if resolved is None:
            raise FileNotFoundError(
                f"WLW_SIF_RUNTIME is not executable or not on PATH: {requested}"
            )
        return resolved

    # Prefer an explicitly loaded SingularityCE module over a system Apptainer.
    # Nano4 exposes both commands, and module load singularity/4.3.7 places the
    # requested SingularityCE binary on PATH while /usr/bin/apptainer remains.
    for candidate in ("singularity", "apptainer"):
        resolved = shutil.which(candidate)
        if resolved is not None:
            return resolved
    raise FileNotFoundError(
        "Neither apptainer nor singularity is on PATH. Load the HPC module or "
        "set WLW_SIF_RUNTIME to the executable."
    )


def _sif_directory() -> Path:
    configured = os.environ.get("WLW_SIF_DIR")
    return Path(configured).expanduser().resolve() if configured else ROOT / "sif"


def sif_image_path(stage: str, *, require_exists: bool = True) -> Path:
    try:
        environment_name, filename = SIF_IMAGES[stage]
    except KeyError as exc:
        raise ValueError(f"Unknown WLW pipeline stage: {stage!r}") from exc
    configured = os.environ.get(environment_name)
    image = (
        Path(configured).expanduser().resolve()
        if configured
        else (_sif_directory() / filename).resolve()
    )
    if require_exists and not image.is_file():
        raise FileNotFoundError(
            f"SIF for {stage} does not exist: {image}. Set {environment_name} "
            "or WLW_SIF_DIR."
        )
    return image


def _container_run_path(path: Path) -> str:
    resolved = resolve_run_path(path)
    return "/run/" + resolved.relative_to(RUN_ROOT.resolve()).as_posix()


def _container_config_path(path: Path) -> str:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Component config does not exist: {resolved}")
    try:
        relative = resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"Component config must stay below {ROOT}: {resolved}") from exc
    return "/app/" + relative.as_posix()


def _bind_argument(source: Path, target: str, mode: str) -> str:
    source_text = str(source.resolve())
    if "," in source_text or ":" in source_text:
        raise ValueError(
            "Singularity bind source cannot contain ',' or ':' in this runner: "
            f"{source_text}"
        )
    return f"{source_text}:{target}:{mode}"


def build_sif_command(
    stage: str,
    inputs: list[Path],
    output: Path,
    config: Path,
    external_wsi_mounts: list[tuple[Path, str]],
    *,
    runtime: str | None = None,
    runtime_config: Path | None = None,
) -> list[str]:
    """Return one hermetic SIF command for ``run_pipeline.run_component``."""

    try:
        module = COMPONENT_MODULES[stage]
    except KeyError as exc:
        raise ValueError(f"Unknown WLW pipeline stage: {stage!r}") from exc

    command = [
        _runtime_path(runtime),
        "exec",
        "--cleanenv",
        "--no-home",
        "--pwd",
        "/app",
    ]
    if stage in GPU_STAGES:
        command.append("--nv")
    if _true_environment("WLW_SIF_NETWORK_NONE"):
        command.extend(["--net", "--network", "none"])

    command.extend(
        [
            "--env",
            "HF_HUB_OFFLINE=1",
            "--env",
            "TRANSFORMERS_OFFLINE=1",
            "--env",
            "TOKENIZERS_PARALLELISM=false",
            "--env",
            "PYTHONDONTWRITEBYTECODE=1",
            "--env",
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            "--env",
            "TORCHINDUCTOR_CACHE_DIR=/run/cache/person_d/torchinductor",
            "--bind",
            _bind_argument(REFERENCE_ROOT, "/reference", "ro"),
            "--bind",
            _bind_argument(RUN_ROOT, "/run", "rw"),
        ]
    )
    for source, target in external_wsi_mounts:
        command.extend(["--bind", _bind_argument(source, target, "ro")])
    container_config = _container_config_path(config)
    if runtime_config is not None:
        resolved_runtime_config = resolve_run_path(runtime_config)
        if not resolved_runtime_config.is_file():
            raise FileNotFoundError(
                f"Runtime component config does not exist: {resolved_runtime_config}"
            )
        command.extend(
            [
                "--bind",
                _bind_argument(resolved_runtime_config, container_config, "ro"),
            ]
        )

    command.extend([str(sif_image_path(stage)), "python", "-m", module])
    for input_path in inputs:
        command.extend(["--input", _container_run_path(input_path)])
    command.extend(
        [
            "--output",
            _container_run_path(output),
            "--config",
            container_config,
        ]
    )
    return command


def main() -> None:
    from pipeline import run_pipeline

    run_pipeline.main(default_executor="sif")


if __name__ == "__main__":
    main()
