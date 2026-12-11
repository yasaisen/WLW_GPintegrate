from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

os.environ.setdefault("MPLCONFIGDIR", "/tmp/wlw-matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluation import METRIC_VERSION

from .io_utils import write_csv, write_json, write_jsonl


def _fraction_axis_limits(values: list[float] | tuple[float, ...]) -> tuple[float, float]:
    minimum = min(values)
    maximum = max(values)
    if minimum >= 0 and maximum <= 1:
        return 0.0, 1.0
    lower = min(0.0, minimum)
    upper = max(0.0, maximum)
    margin = max(0.02, (upper - lower) * 0.08)
    return lower - margin, upper + margin


def write_evaluation(
    output_dir: str | Path,
    result: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
    provenance: Mapping[str, Any],
) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "figures").mkdir(exist_ok=True)
    summary = dict(result["summary"])
    summary["metric_version"] = METRIC_VERSION
    write_json(output / "evaluation_config.json", config)
    write_json(output / "provenance.json", provenance)
    write_json(output / "summary.json", summary)
    write_json(output / "metric_details.json", result.get("metric_details", {}))
    write_json(output / "evaluation_errors.json", result.get("errors", []))

    normalized_result = dict(result)
    normalized_result.setdefault("per_case", [])
    normalized_result.setdefault("per_roi", [])
    normalized_result.setdefault("per_class", [])
    file_map = {
        "per_case": ("per_case.csv", "csv"),
        "per_roi": ("per_roi.jsonl", "jsonl"),
        "per_class": ("per_class.csv", "csv"),
        "per_query": ("per_query.csv", "csv"),
        "per_chunk_judgment": ("per_chunk_judgment.csv", "csv"),
        "per_condition_option": ("per_condition_option.csv", "csv"),
        "k_comparison": ("k_comparison.csv", "csv"),
        "condition_per_query": ("condition_per_query.csv", "csv"),
        "per_dxitem": ("per_dxitem.csv", "csv"),
        "per_hospital": ("per_hospital.csv", "csv"),
        "occurrence_matching": ("occurrence_matching.jsonl", "jsonl"),
        "per_attribute": ("per_attribute.csv", "csv"),
        "per_image_attribute": ("per_image_attribute.jsonl", "jsonl"),
        "golden_strata": ("golden_strata.csv", "csv"),
        "bracs_pseudo_agreement": ("bracs_pseudo_agreement.csv", "csv"),
        "e_per_roi": ("e_per_roi.jsonl", "jsonl"),
        # wlw_eval_v1.2 supplementary files
        "candidate_budget_curve": ("candidate_budget_curve.csv", "csv"),
        "score_uncertainty_strata": ("score_uncertainty_strata.csv", "csv"),
    }
    for key, (filename, kind) in file_map.items():
        if key not in normalized_result:
            continue
        rows = normalized_result.get(key) or []
        if kind == "csv":
            write_csv(output / filename, rows)
        else:
            write_jsonl(output / filename, rows)

    _summary_figure(output / "figures" / "summary_metrics.png", summary)
    (output / "report_zh-TW.md").write_text(_render_report(summary, result), encoding="utf-8")
    return output


def _summary_figure(path: Path, summary: Mapping[str, Any]) -> None:
    metrics = summary.get("metrics", {})
    entries = [
        (name, item.get("value"))
        for name, item in metrics.items()
        if isinstance(item, Mapping) and isinstance(item.get("value"), (int, float)) and item.get("unit") == "fraction"
    ]
    # Plot every fraction metric (previously the first 20 only, which hid H CaseHit/Top-K metrics).
    if not entries:
        path.with_suffix(".txt").write_text("沒有可繪製的 fraction 指標。\n", encoding="utf-8")
        return
    labels, values = zip(*entries)
    figure_height = max(4.0, len(entries) * 0.35)
    fig, ax = plt.subplots(figsize=(10, figure_height))
    positions = range(len(entries))
    ax.barh(list(positions), values)
    ax.set_yticks(list(positions), labels=labels, fontsize=7)
    ax.set_xlim(*_fraction_axis_limits(values))
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("fraction")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _render_report(summary: Mapping[str, Any], result: Mapping[str, Any]) -> str:
    experiment = summary.get("experiment_id", "unknown")
    cohort = summary.get("cohort", {})
    lines = [
        f"# {experiment} 評估報告",
        "",
        f"- 指標版本：`{summary.get('metric_version', METRIC_VERSION)}`",
        f"- 預期樣本數：{cohort.get('expected_case_count', cohort.get('expected_query_k_pairs', 'N/A'))}",
        f"- 觀察樣本數：{cohort.get('observed_case_count', cohort.get('observed_query_k_pairs', 'N/A'))}",
        "",
        "## 狀態統計",
        "",
    ]
    status_counts = summary.get("status_counts", {})
    if status_counts:
        for status, count in sorted(status_counts.items()):
            lines.append(f"- `{status}`：{count}")
    else:
        lines.append("- 無狀態資料。")
    lines.extend(["", "## 主要指標", "", "| 指標 | 值 | 聚合 | 分母／eligible | null 原因 |", "|---|---:|---|---|---|"])
    for name, item in summary.get("metrics", {}).items():
        if not isinstance(item, Mapping):
            continue
        value = item.get("value")
        rendered = "N/A" if value is None else f"{value:.6f}" if isinstance(value, float) else str(value)
        denominator = item.get("denominator")
        eligible = item.get("eligible_n")
        total = item.get("total_n")
        den_text = f"den={denominator}; eligible={eligible}/{total}"
        lines.append(f"| `{name}` | {rendered} | {item.get('aggregation')} | {den_text} | {item.get('null_reason') or ''} |")

    lines.extend(["", "## 解讀限制", ""])
    if experiment in {"Exp-1", "Exp-2", "Exp-3"}:
        lines.extend(
            [
                "- BRACS 只標示代表性區域；未重疊區域是未驗證，不是已證實 false positive。",
                "- other-class reference 不是臨床上絕對不應保留的證據。",
                "- 幾何命中描述與已標註 reference 的一致性，不等同臨床正確性。",
                "- G 的 paired selectivity 是同案 target CER 減 other CER；未配對平均差另列，兩者不可互換。",
                "- Random baseline 同時列出條件化 case-ratio 與 aggregate hit-rate ratio，解讀時須依指標名稱區分。",
                "- v1.2 補充：`*.case_hit_single_{iop,iou}_*` 為 overlap 量測敏感度分析，主要 CaseHit 仍為 `H.case_hit_single_iogt_*`；"
                "IoP 對小於 GT 的候選特別寬鬆，不可單獨解讀。",
                "- v1.2 補充：`F.candidate_area_fraction_of_slide` 與 `F.area_ordered_budget_target_coverage_top*` 為描述性指標；"
                "E 沒有排序，依面積排序只是描述，不是 ranking；分母為整張 slide（level-0 外框），不是組織面積。",
            ]
        )
        clee_mode = summary.get("clee_run_mode") or {}
        if clee_mode.get("provisional"):
            lines.append(
                f"- **暫定結果**：CLEE 實際設定 {clee_mode.get('effective')} 不是正式設定 {clee_mode.get('official')}"
                "（例如本機單卡 context 8／SDPA），H 與 CaseHit／Top-K 只能確認流程可跑通，不可與 HPC 結果比較。",
            )
        if experiment == "Exp-2":
            lines.append("- 本實驗使用固定 type-level reference conditions，屬於帶 reference intervention 的 ablation。")
        if experiment == "Exp-3":
            lines.append("- `H_ce_direct.json` 是 compatibility bridge，並未執行 Person D visual matching。")
    elif experiment == "Exp-4":
        judgment = summary.get("judgment_status", {})
        lines.extend(
            [
                f"- Relevance judgment `human_verified={judgment.get('human_verified')}`，內容指標發布模式 `{judgment.get('content_metric_release_mode')}`"
                + ("（judgment 為規則初評、未經人工核可，內容指標只能作為暫定參考）。" if judgment.get('content_metric_release_mode') == 'accepted_unverified_judgments' else "；目前內容指標僅能依該狀態解讀。"),
                "- 評估七類（N、PB、UDH、FEA、ADH、DCIS、IC）。N 依設計沒有文獻檢索，B 標為 `not_applicable`；B 的 macro 只計有檢索的六類。",
                "- `missing_judgment` 不會自動當 Grade 0；任一有檢索的主查詢不完整時，macro Content Hit/MRR/nDCG 為 N/A。",
                "- C 的主要 macro 為七類；`_model_generated` 排除直接複製 reference 的 criteria（N 的 typeLevel 預設與 reference 完全相同，會灌高分數）；`_five_class` 為舊版五類，可與先前結果比較。",
                "- 常用章節命中只作 coverage 描述，不能代替 relevance grade。",
                "- C 是與固定 type-level reference 的一致性，不是臨床正確率。",
            ]
        )
    elif experiment == "Exp-5":
        lines.extend(
            [
                "- 正式 production scope 僅為 Histologic_Type；全 reference DxItems 是交付覆蓋診斷。",
                "- Exact Text 與 DxResultCls 分開發布；數值以非數值識別欄位獨立配對，不以 exact-text 命中篩選。",
                "- 正規化只使用確定性文字、標點、大小寫與單位規則，沒有用模型判斷語意近似。",
            ]
        )
    elif experiment == "Exp-6":
        consensus_missing = (
            summary.get("metrics", {}).get("D.consensus_any_hit", {}).get("null_reason")
            == "missing_consensus_prediction"
        )
        lines.extend(
            [
                "- Golden reference 是稀疏 observed labels；未列出的標籤不視為陰性。",
                "- BRACS 結果名稱是 pseudo-label agreement，不是病理專家 GT accuracy。",
                "- Pseudo-reference Unable to confirm 是 reference_unverified，排除主要 agreement 分母。",
                (
                    "- 輸入 artifact 僅含單模型輸出；PLIP 與 Consensus 指標為 N/A，final-output 與可用模型分開發布。"
                    if consensus_missing
                    else "- Consensus 沒有排序，故只發布 any-hit；consensus Top-1 為 N/A。"
                ),
                "- Missing、abstention、reference_unverified 與 unsupported label 分開計數。",
                "- v1.2 補充：score entropy／top1–top2 margin 與 margin 三分位分層命中率為描述性不確定度診斷；"
                "三分位切點於各資料集已評估欄位上計算，記於 `metric_details.score_uncertainty`。",
            ]
        )
    elif experiment == "Exp-7":
        parity = summary.get("h_parity", {})
        lines.extend(
            [
                f"- Production policy：`{summary.get('production_policy')}`；同一份 J／G 上離線套用其他 policy，CLEE 未重跑，故只比較 G 階段。",
                f"- Production policy 重算與 H artifact 的一致性檢查：{parity}（不一致的 case 會被標為 invalid_artifact）。",
                "- `no_filter` 是對照組（G = 所有可評估的 F 候選），`strict_must_true_and_must_false` 是 person_d 2.3.0 舊規則，`any_positive_condition_hit` 是 2.3.1–2.3.2 規則。",
                "- 候選規則：`positive_non_normal_condition_hit`（b，所有 normal 選項皆不作為選入證據）與 `tiered_normal_condition_hit`（c，normal 非虛無選項需 MT/HPT 才算）；兩者 Normal(N) 例外，均為離線比較，非 production。",
                f"- Production 虛無選項（null options）reference SHA-256：`{summary.get('production_null_options_sha256')}`；只命中虛無選項的 ROI 不選入，Normal(N) 條件例外。",
                "- Score threshold 曲線只是對 production score 的離線描述，不代表正式 selection policy。",
                "- CER 與 selectivity 皆為與已標註 reference 的幾何一致性，不是臨床正確率。",
            ]
        )
    elif experiment == "Exp-8":
        lines.extend(
            [
                "- Replicate：同一演算法重複執行的 J 應完全一致；label agreement < 1 或分數差 > 數值誤差即代表不可重現。",
                "- MPP variant：Golden 圖片多數缺 MPP（預設補 1.0）；各 variant 只改變補值，比較抽取結果對 MPP 假設的敏感度。",
                "- MPP 差異以 image 為單位做 paired bootstrap；golden 標註稀疏，未列出的標籤不視為陰性。",
            ]
        )
    elif experiment == "Exp-9":
        lines.extend(
            [
                "- 時間取自 runner manifest 記錄的各 stage elapsed_seconds，含容器啟動與模型載入，不是純推論時間。",
                "- 不同機台（本機 RTX 4090 vs HPC）與不同 CLEE 設定（context 8／SDPA vs 500／PP4／FA3）的時間不可直接比較。",
                "- `passed_to_hpc_pending` 表示 HPC CLEE 尚未完成，不可視為成功案例。",
            ]
        )
    errors = result.get("errors", [])
    lines.extend(["", "## 評估異常", "", f"共記錄 {len(errors)} 筆 missing／invalid／excluded 事件；詳見 `evaluation_errors.json`。", ""])
    return "\n".join(lines)

