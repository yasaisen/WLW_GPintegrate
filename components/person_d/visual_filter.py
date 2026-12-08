"""Compatibility E + G -> H entrypoint using the same two-stage implementation."""

from __future__ import annotations

from components.person_d.matching_filter import build_h_artifact
from components.person_d.visual_attribute_extraction import (
    build_example_artifact,
    run_native_extraction,
)
from contracts.runtime import cli_parser, load_config, load_inputs, write_artifact


def main() -> None:
    args = cli_parser(
        "丁: compatibility visual filter (E + G -> in-memory J -> H)"
    ).parse_args()
    inputs = load_inputs(args.input, ["E.ROIs", "G.VisualAttributeQueries"])
    config = load_config(args.config)
    if config.get("mode") == "native":
        j_artifact = run_native_extraction(inputs["E.ROIs"], config)
    else:
        j_artifact = build_example_artifact(inputs["E.ROIs"], config)
    artifact = build_h_artifact(
        j_artifact, inputs["G.VisualAttributeQueries"], config
    )
    write_artifact(artifact, args.output, "H.MatchedROIs")


if __name__ == "__main__":
    main()
