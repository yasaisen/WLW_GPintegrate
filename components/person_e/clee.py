from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from components.person_e.adapter import (
    FINAL_RESULT_KEY,
    BackendResult,
    CheckpointSupport,
    load_checkpoint_support,
    run_backend,
)
from components.person_e.dynamic_embedding import dynamic_embedding_options
from components.person_e.selection import (
    ALGORITHM,
    ALGORITHM_VERSION,
    SELECTION_SCOPE,
    SELECTION_SOURCE,
)
from contracts.metadata import ensure_same_case, iter_rois, single_case
from contracts.paths import sibling_logical_path
from contracts.runtime import cli_parser, load_config, load_inputs, write_artifact


NO_QUERY_REASON = "no_visual_attribute_query_for_dx_pair"


def _reject_legacy_condition_provenance(payload: Mapping[str, Any]) -> None:
    """Prevent pre-isolation H artifacts from re-entering inference."""

    references = payload.get("reference_versions", {})
    if not isinstance(references, Mapping):
        return
    learned = references.get("learnable_query_generation", {})
    legacy = "type_level_visual_attrs" in references or (
        isinstance(learned, Mapping) and "attribute_reference" in learned
    )
    if legacy:
        raise ValueError(
            "H provenance predates the condition-free inference template; "
            "regenerate G and H before running Person E"
        )
    condition_free = isinstance(
        references.get("visual_attribute_template"), Mapping
    )
    example_stub = isinstance(references.get("example_query_stub"), Mapping)
    if not condition_free and not example_stub:
        raise ValueError(
            "H provenance does not establish a condition-free inference "
            "template; regenerate G and H before running Person E"
        )


def _mapped_case_result(
    record: Mapping[str, Any],
    DxItem: str,
    support: CheckpointSupport,
    allow_unseen_DxResult: bool = False,
) -> tuple[str | None, str]:
    raw_result = record.get("DxResultCls")
    if isinstance(raw_result, str) and support.supports(DxItem, raw_result):
        return raw_result, "structured_report.DxResultCls"

    mapped_results = set()
    for query in record.get("visualAttrQueries", []):
        criteria = query.get("diagnosticCriteria")
        if (
            query.get("criteria_status") == "mapped"
            and isinstance(criteria, Mapping)
            and isinstance(criteria.get("DxResult"), str)
            and support.supports(DxItem, str(criteria["DxResult"]))
        ):
            mapped_results.add(str(criteria["DxResult"]))
    if len(mapped_results) == 1:
        return next(iter(mapped_results)), "visualAttrQueries.diagnosticCriteria.DxResult"
    if len(mapped_results) > 1:
        raise ValueError(
            f"DxPair {record.get('dx_pair_id')} maps to multiple CLEE results: "
            f"{sorted(mapped_results)}"
        )
    # A reported result outside the checkpoint label space is scored with a
    # dynamically generated anchor only when explicitly enabled (native backend).
    # Only the structured-report value is trusted for this; G criteria are not.
    if (
        allow_unseen_DxResult
        and isinstance(raw_result, str)
        and raw_result.strip()
        and support.supports(DxItem)
    ):
        return raw_result, "structured_report.DxResultCls:checkpoint_unseen"
    return None, "unresolved"


def _matching_events(
    roi: Mapping[str, Any],
    dx_pair_id: str,
) -> list[Mapping[str, Any]]:
    return [
        event
        for event in roi["selection_history"]
        if event["stage"] == "visual_attributes_matching_filter"
        and event.get("dx_pair_id") == dx_pair_id
    ]


def _selected_upstream_query_ids(
    roi: Mapping[str, Any],
    dx_pair_id: str,
) -> list[str] | None:
    """Return provenance for an upstream-selected ROI.

    A missing selection is represented by ``None``.  An empty list means the
    ROI was selected without query provenance, as in the CE-direct bridge.
    Keeping those states distinct preserves CLEE's original all-candidate
    inference semantics while retaining Person D query IDs when available.
    """

    selected_events = [
        event
        for event in _matching_events(roi, dx_pair_id)
        if event["status"] == "selected" and event["selected"] is True
    ]
    if not selected_events:
        return None
    return [
        str(event["query_id"])
        for event in selected_events
        if event.get("query_id")
    ]


def _clee_event(
    *,
    config: Mapping[str, Any],
    support: CheckpointSupport,
    dx_pair_id: str | None,
    action: str,
    status: str,
    reason: str,
    query_ids: list[str] | None = None,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "stage": "clee",
        "owner": "person_E",
        "artifact_contract": "I.CLEESelectedROIs",
        "action": action,
        "status": status,
        "selected": status == "selected",
        "reason": reason,
        "producer": config["component_version"],
        "backend": config["backend"]["mode"],
        "support_source": sibling_logical_path(support.config_path),
    }
    if support.checkpoint_epoch is not None:
        event["checkpoint_epoch"] = support.checkpoint_epoch
    if dx_pair_id is not None:
        event["dx_pair_id"] = dx_pair_id
    if query_ids:
        event["upstream_query_ids"] = sorted(set(query_ids))
    return event


def _inference_payload(
    source_payload: dict[str, Any],
    eligible_roi_ids: set[str],
    DxItem: str,
    case_result: str,
) -> dict[str, Any]:
    payload = deepcopy(source_payload)
    payload["DxItem_list"] = [DxItem]
    case = payload["case_list"][0]
    item_record = deepcopy(case["structured_report"]["DxItems"][DxItem])
    item_record["DxResultCls"] = case_result
    case["structured_report"]["DxItems"] = {DxItem: item_record}
    for block in case["tissue_blocks"]:
        for stain in block["stains"]:
            stain["roi_list"] = [
                roi
                for roi in stain["roi_list"]
                if roi["roi_id"] in eligible_roi_ids
            ]
            stain["roi_num"] = len(stain["roi_list"])
            for roi in stain["roi_list"]:
                roi.pop("pseudo_DxPair", None)
    return payload


def _merge_pseudo_dx_pair(
    roi: dict[str, Any], DxItem: str, trace: Mapping[str, Any]
) -> None:
    """Merge one DxItem trace without discarding earlier CLEE predictions."""

    target = roi.setdefault("pseudo_DxPair", {})
    if not isinstance(target, dict):
        raise ValueError(f"ROI {roi.get('roi_id')} has an invalid pseudo_DxPair")
    for layer_key, raw_predictions in trace.items():
        if not isinstance(raw_predictions, Mapping) or DxItem not in raw_predictions:
            raise ValueError(
                f"CLEE trace for ROI {roi.get('roi_id')}/{DxItem} has an invalid "
                f"layer {layer_key!r}"
            )
        layer = target.setdefault(str(layer_key), {})
        if not isinstance(layer, dict):
            raise ValueError(
                f"ROI {roi.get('roi_id')} pseudo_DxPair layer {layer_key!r} is invalid"
            )
        if DxItem in layer:
            raise ValueError(
                f"ROI {roi.get('roi_id')} already contains a {DxItem} CLEE prediction"
            )
        layer[DxItem] = deepcopy(raw_predictions[DxItem])


def _prediction_event(
    *,
    config: Mapping[str, Any],
    support: CheckpointSupport,
    dx_pair_id: str,
    DxItem: str,
    trace: Mapping[str, Any],
    selection_detail: Mapping[str, Any] | None,
    query_ids: list[str],
) -> dict[str, Any]:
    final_predictions = trace.get(FINAL_RESULT_KEY)
    if not isinstance(final_predictions, Mapping):
        raise ValueError(f"CLEE prediction for {dx_pair_id} has no finalResult")
    prediction = final_predictions.get(DxItem)
    if not isinstance(prediction, Mapping):
        raise ValueError(
            f"CLEE finalResult for {dx_pair_id} has no {DxItem} prediction"
        )
    assigned_as_ref = prediction.get("assigned_as_ref")
    if not isinstance(assigned_as_ref, bool):
        raise ValueError(
            f"CLEE finalResult for {dx_pair_id}/{DxItem} must decide assigned_as_ref"
        )
    importance = prediction.get("importance")
    if not isinstance(importance, (int, float)) or isinstance(importance, bool):
        raise ValueError(
            f"CLEE finalResult for {dx_pair_id}/{DxItem} requires a numeric "
            "evidence score in importance"
        )
    evidence_score = float(importance)
    if not -1.0 <= evidence_score <= 1.0:
        raise ValueError(
            f"CLEE finalResult for {dx_pair_id}/{DxItem} has an invalid "
            "cosine evidence score"
        )
    selection_source = prediction.get("selection_source")
    cluster = prediction.get("cluster")
    cluster_high = prediction.get("cluster_high")
    cluster_selected = prediction.get("cluster_selected")
    km2 = prediction.get("km2")
    if selection_source != SELECTION_SOURCE:
        raise ValueError(
            f"CLEE finalResult for {dx_pair_id}/{DxItem} is not a KM2 decision"
        )
    if cluster not in ("low", "high", "undifferentiated"):
        raise ValueError(
            f"CLEE finalResult for {dx_pair_id}/{DxItem} has an invalid cluster"
        )
    if (
        not isinstance(cluster_selected, bool)
        or cluster_selected is not assigned_as_ref
    ):
        raise ValueError(
            f"CLEE finalResult for {dx_pair_id}/{DxItem} has inconsistent KM2 selection"
        )
    expected_cluster_high = {
        "low": False,
        "high": True,
        "undifferentiated": None,
    }[cluster]
    if cluster_high is not expected_cluster_high:
        raise ValueError(
            f"CLEE finalResult for {dx_pair_id}/{DxItem} has inconsistent cluster_high"
        )
    expected_selected = cluster in ("high", "undifferentiated")
    if assigned_as_ref is not expected_selected:
        raise ValueError(
            f"CLEE finalResult for {dx_pair_id}/{DxItem} has inconsistent cluster selection"
        )
    if (
        not isinstance(km2, Mapping)
        or km2.get("algorithm") != ALGORITHM
        or km2.get("algorithm_version") != ALGORITHM_VERSION
        or km2.get("scope") != SELECTION_SCOPE
        or km2.get("cluster") != cluster
        or km2.get("cluster_high") is not cluster_high
    ):
        raise ValueError(
            f"CLEE finalResult for {dx_pair_id}/{DxItem} has inconsistent KM2 diagnostics"
        )

    if selection_detail is not None:
        if selection_detail.get("effective_assigned_as_ref") is not assigned_as_ref:
            raise ValueError(
                f"CLEE selection audit for {dx_pair_id}/{DxItem} disagrees "
                "with assigned_as_ref"
            )
        if selection_detail.get("selection_source") != SELECTION_SOURCE:
            raise ValueError(
                f"CLEE selection audit for {dx_pair_id}/{DxItem} is not KM2"
            )

    if assigned_as_ref and cluster == "undifferentiated":
        reason = "km2_undifferentiated_selected"
    elif assigned_as_ref:
        reason = "km2_high_cluster_selected"
    else:
        reason = "km2_low_cluster_rejected"

    numeric_layers = sorted(
        int(layer_key)
        for layer_key in trace
        if layer_key != FINAL_RESULT_KEY and str(layer_key).isdigit()
    )
    if not numeric_layers:
        raise ValueError(f"CLEE prediction for {dx_pair_id} has no numeric layer")
    if km2.get("layer_idx") != numeric_layers[-1]:
        raise ValueError(
            f"CLEE finalResult for {dx_pair_id}/{DxItem} has an invalid KM2 layer"
        )

    event = _clee_event(
        config=config,
        support=support,
        dx_pair_id=dx_pair_id,
        action="evidence_evaluated",
        status="selected" if assigned_as_ref else "rejected",
        reason=reason,
        query_ids=query_ids,
    )
    event.update(
        {
            "assigned_as_ref": assigned_as_ref,
            "layer_idx": numeric_layers[-1],
            "chunk_idx": int(prediction["chunk_idx"]),
            "selection_source": SELECTION_SOURCE,
            "cluster": cluster,
            "cluster_high": cluster_high,
        }
    )
    event["score"] = evidence_score
    return event


def _record_support(
    DxItem: str,
    record: Mapping[str, Any],
    support: CheckpointSupport,
    allow_unseen_DxResult: bool = False,
) -> tuple[str | None, str | None, str]:
    if DxItem not in support.effective_DxItem_list:
        return None, "unsupported_dx_item", "unresolved"
    case_result, source = _mapped_case_result(
        record, DxItem, support, allow_unseen_DxResult
    )
    if case_result is None:
        return None, "unsupported_dx_result", source
    return case_result, None, source


def main() -> None:
    args = cli_parser(
        "戊: run or adapt inference-only CLEE and append auditable ROI decisions"
    ).parse_args()
    inputs = load_inputs(args.input, ["D.DxPairs", "H.MatchedROIs"])
    d_artifact = inputs["D.DxPairs"]
    h_artifact = inputs["H.MatchedROIs"]
    config = load_config(args.config)
    backend_config = config.get("backend", {})
    backend_model_config = (
        backend_config.get("model", {})
        if isinstance(backend_config, Mapping)
        else {}
    )
    if (
        isinstance(backend_config, Mapping)
        and backend_config.get("mode") == "native"
        and isinstance(backend_model_config, Mapping)
        and backend_model_config.get("attn_implementation")
        == "flash_attention_3"
        and backend_model_config.get("dtype") != "bfloat16"
    ):
        raise ValueError(
            "Native CLEE flash_attention_3 requires backend.model.dtype=bfloat16"
        )
    if (
        isinstance(backend_config, Mapping)
        and backend_config.get("mode") == "native"
        and config.get("max_roi_dxitem_inputs_per_forward") == 500
        and (
            not isinstance(backend_model_config, Mapping)
            or backend_model_config.get("pp_num_gpus") != 4
        )
    ):
        raise ValueError("Native CLEE roi_context=500 requires pp_num_gpus=4")
    if (
        isinstance(backend_config, Mapping)
        and backend_config.get("mode") == "native"
        and config.get("max_roi_dxitem_inputs_per_forward") == 500
        and (
            not isinstance(backend_model_config, Mapping)
            or backend_model_config.get("attn_implementation")
            != "flash_attention_3"
        )
    ):
        raise ValueError(
            "Native CLEE roi_context=500 requires flash_attention_3"
        )
    _reject_legacy_condition_provenance(h_artifact["payload"])
    case_id = ensure_same_case(d_artifact, h_artifact)
    d_case = single_case(d_artifact)
    h_case = single_case(h_artifact)
    payload = deepcopy(h_artifact["payload"])
    support = load_checkpoint_support(config)

    d_records = d_case["structured_report"]["DxItems"]
    h_records = h_case["structured_report"]["DxItems"]
    if set(d_records) != set(h_records):
        raise ValueError("D/H structured_report DxItem keys do not match")

    roi_entries = list(iter_rois(payload))
    backend_statuses: list[str] = []
    result_sources: dict[str, str] = {}
    selection_summaries: dict[str, dict[str, Any]] = {}
    backend_model = config.get("backend", {}).get("model", {})
    configured_pp_num_gpus = (
        backend_model.get("pp_num_gpus")
        if isinstance(backend_model, Mapping)
        else None
    )
    backend_mode = config.get("backend", {}).get("mode")
    if backend_mode != "native":
        parallelism_mode = "not_applicable"
    elif configured_pp_num_gpus is None:
        parallelism_mode = "automatic"
    elif isinstance(configured_pp_num_gpus, int) and configured_pp_num_gpus > 1:
        parallelism_mode = "pipeline_parallel"
    else:
        parallelism_mode = "single_gpu"
    model_parallelism: dict[str, Any] = {
        "mode": parallelism_mode,
        "requested_num_gpus": configured_pp_num_gpus,
        "visible_num_gpus": None,
        "text_layers_on_gpu": None,
        "vision_device": None,
    }
    attention_backend: dict[str, Any] = {
        "implementation": (
            backend_model.get("attn_implementation")
            if isinstance(backend_model, Mapping)
            else None
        ),
        "package": None,
        "package_version": None,
    }

    if not d_records:
        for _, roi in roi_entries:
            roi["selection_history"].append(
                _clee_event(
                    config=config,
                    support=support,
                    dx_pair_id=None,
                    action="inference_skipped",
                    status="skipped",
                    reason="no_diagnostic_pair",
                )
            )

    dynamic_options = dynamic_embedding_options(config)
    dynamic_by_DxItem: dict[str, dict[str, Any]] = {}
    for DxItem, d_record in d_records.items():
        h_record = h_records[DxItem]
        dx_pair_id = str(d_record["dx_pair_id"])
        if h_record.get("dx_pair_id") != dx_pair_id:
            raise ValueError(f"D/H dx_pair_id mismatch for {DxItem}")
        case_result, unsupported_reason, result_source = _record_support(
            DxItem=DxItem,
            record=h_record,
            support=support,
            allow_unseen_DxResult=dynamic_options is not None,
        )
        result_sources[DxItem] = result_source

        all_query_ids = [
            str(query["query_id"])
            for query in h_record.get("visualAttrQueries", [])
        ]
        eligible_roi_ids: set[str] = set()
        selected_query_ids_by_roi: dict[str, list[str]] = {}
        reference_stains = {str(value) for value in d_record.get("referenceWSI", [])}
        for stain, roi in roi_entries:
            if reference_stains and str(stain["stain_id"]) not in reference_stains:
                continue
            query_ids = _selected_upstream_query_ids(roi, dx_pair_id)
            if query_ids is not None:
                eligible_roi_ids.add(roi["roi_id"])
                selected_query_ids_by_roi[roi["roi_id"]] = query_ids

        if unsupported_reason is not None:
            for _, roi in roi_entries:
                roi["selection_history"].append(
                    _clee_event(
                        config=config,
                        support=support,
                        dx_pair_id=dx_pair_id,
                        action="inference_skipped",
                        status="skipped",
                        reason=unsupported_reason,
                        query_ids=all_query_ids,
                    )
                )
            continue

        if not eligible_roi_ids:
            backend_statuses.append("skipped_no_eligible_rois")
            # A dx_pair without any visual-attribute query (e.g. a non-Histologic_Type
            # DxItem such as Microcalcification in the CDE pipeline) never reached the
            # visual filter, so no ROI was "rejected" upstream; say so explicitly.
            skip_reason = (
                "upstream_visual_filter_rejected"
                if all_query_ids
                else NO_QUERY_REASON
            )
            for _, roi in roi_entries:
                roi["selection_history"].append(
                    _clee_event(
                        config=config,
                        support=support,
                        dx_pair_id=dx_pair_id,
                        action="inference_skipped",
                        status="skipped",
                        reason=skip_reason,
                        query_ids=all_query_ids,
                    )
                )
            continue

        inference_payload = _inference_payload(
            source_payload=payload,
            eligible_roi_ids=eligible_roi_ids,
            DxItem=DxItem,
            case_result=str(case_result),
        )
        backend_result: BackendResult = run_backend(
            input_payload=inference_payload,
            DxItem=DxItem,
            case_label=str(case_result),
            support=support,
            config=config,
        )
        backend_statuses.append(backend_result.execution_status)
        if backend_result.selection_summary:
            selection_summaries[DxItem] = dict(
                backend_result.selection_summary
            )
        reported_dynamic = backend_result.execution_metadata.get(
            "dynamic_embedding"
        )
        if isinstance(reported_dynamic, Mapping):
            dynamic_by_DxItem[DxItem] = dict(reported_dynamic)
        reported_parallelism = backend_result.execution_metadata.get(
            "model_parallelism"
        )
        if isinstance(reported_parallelism, Mapping) and reported_parallelism:
            reported = dict(reported_parallelism)
            if (
                model_parallelism["visible_num_gpus"] is not None
                and model_parallelism != reported
            ):
                raise RuntimeError(
                    "Native CLEE returned inconsistent model-parallel metadata"
                )
            model_parallelism = reported
        reported_attention = backend_result.execution_metadata.get(
            "attention_backend"
        )
        if isinstance(reported_attention, Mapping) and reported_attention:
            reported = dict(reported_attention)
            if (
                attention_backend["package_version"] is not None
                and attention_backend != reported
            ):
                raise RuntimeError(
                    "Native CLEE returned inconsistent attention metadata"
                )
            attention_backend = reported

        if backend_result.execution_status != "backend_deferred":
            returned_ids = set(backend_result.predictions_by_roi_id)
            if returned_ids != eligible_roi_ids:
                raise ValueError(
                    "CLEE output ROI set does not match submitted eligible ROI set: "
                    f"missing={sorted(eligible_roi_ids - returned_ids)}, "
                    f"unexpected={sorted(returned_ids - eligible_roi_ids)}"
                )

        for _, roi in roi_entries:
            roi_id = roi["roi_id"]
            if roi_id not in eligible_roi_ids:
                roi["selection_history"].append(
                    _clee_event(
                        config=config,
                        support=support,
                        dx_pair_id=dx_pair_id,
                        action="inference_skipped",
                        status="skipped",
                        reason="upstream_visual_filter_rejected",
                        query_ids=all_query_ids,
                    )
                )
                continue
            if backend_result.execution_status == "backend_deferred":
                roi["selection_history"].append(
                    _clee_event(
                        config=config,
                        support=support,
                        dx_pair_id=dx_pair_id,
                        action="inference_skipped",
                        status="skipped",
                        reason="clee_backend_deferred",
                        query_ids=selected_query_ids_by_roi[roi_id],
                    )
                )
                continue

            trace = backend_result.predictions_by_roi_id[roi_id]
            _merge_pseudo_dx_pair(roi, DxItem, trace)
            roi["selection_history"].append(
                _prediction_event(
                    config=config,
                    support=support,
                    dx_pair_id=dx_pair_id,
                    DxItem=DxItem,
                    trace=trace,
                    selection_detail=(
                        backend_result.selection_by_roi_id.get(roi_id)
                    ),
                    query_ids=selected_query_ids_by_roi[roi_id],
                )
            )

    clee_events = [
        event
        for _, roi in roi_entries
        for event in roi["selection_history"]
        if event["stage"] == "clee"
    ]
    payload.setdefault("reference_versions", {})["clee_inference"] = {
        "backend": config["backend"]["mode"],
        "execution_statuses": sorted(set(backend_statuses)) or ["not_invoked"],
        "checkpoint_config_path": sibling_logical_path(support.config_path),
        "checkpoint_epoch": support.checkpoint_epoch,
        "selection_algorithm": ALGORITHM,
        "selection_algorithm_version": ALGORITHM_VERSION,
        "selection_source": SELECTION_SOURCE,
        "selection_scope": SELECTION_SCOPE,
        "selection_max_k": None,
        "fallback_enabled": False,
        "selection_summaries": selection_summaries,
        "model_parallelism": model_parallelism,
        "attention_backend": attention_backend,
        "support_policy": (
            "checkpoint_active_label_space"
            if config.get("wlw_supported_dx_items") is None
            else "configured_intersection"
        ),
        "configured_wlw_supported_dx_items": (
            None
            if config.get("wlw_supported_dx_items") is None
            else list(config["wlw_supported_dx_items"])
        ),
        "wlw_supported_dx_items": list(support.effective_DxItem_list),
        "checkpoint_active_dx_items": list(support.active_DxItem_list),
        "effective_dx_items": list(support.effective_DxItem_list),
        "active_dx_result_dict": {
            item: list(results)
            for item, results in support.active_DxResult_dict.items()
        },
        "case_result_sources": result_sources,
        "dynamic_DxResult_embeddings": {
            "enabled": dynamic_options is not None,
            "overlay_dir": (
                None
                if dynamic_options is None
                else sibling_logical_path(dynamic_options["overlay_dir"])
            ),
            "by_DxItem": dynamic_by_DxItem,
        },
        "max_roi_dxitem_inputs_per_forward": int(
            config["max_roi_dxitem_inputs_per_forward"]
        ),
        "evaluated_roi_count": sum(
            event["action"] == "evidence_evaluated" for event in clee_events
        ),
        "selected_roi_count": sum(
            event["status"] == "selected" for event in clee_events
        ),
        "rejected_roi_count": sum(
            event["status"] == "rejected" for event in clee_events
        ),
        "skipped_roi_count": sum(
            event["status"] == "skipped" for event in clee_events
        ),
    }

    artifact = {
        "contract": "I.CLEESelectedROIs",
        "schema_version": "2.0",
        "artifact_id": f"I-{case_id}",
        "case_id": case_id,
        "producer": config["component_version"],
        "payload": payload,
    }
    write_artifact(artifact, args.output, "I.CLEESelectedROIs")


if __name__ == "__main__":
    main()
