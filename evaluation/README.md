# WLW Exp-1～Exp-6 evaluators

所有 evaluator 都只讀 pipeline artifact 與 evaluation reference，不執行模型推論，也不會把
BRACS ROI 座標、ROI DxPair 或 pseudo visual attributes 寫回模型輸入。

## 環境

本機正式執行使用 `MVLM_WLW` conda environment：

```bash
conda run -n MVLM_WLW python -m pip install -r evaluation/requirements.txt
```

以下指令均從 `WLW_GPintegrate` repo 根目錄執行。修正版結果放在 sibling `run/evaluation_v2/`，不要與
`run/output/` 的 inference artifact 混合。

## 正式執行

```bash
conda run -n MVLM_WLW python evaluation/Exp-2/evaluator.py \
  --run-root ../run/output/pipeline-for-hpc_exp2 \
  --gt-bracs '../analysis/[metadata]dynamicMPP[BRACStest]_v2.2_2607241501.json' \
  --output-dir ../run/evaluation_v2/Exp-2

conda run -n MVLM_WLW python evaluation/Exp-3/evaluator.py \
  --run-root ../run/output/pipeline-for-hpc_exp3 \
  --gt-bracs '../analysis/[metadata]dynamicMPP[BRACStest]_v2.2_2607241501.json' \
  --output-dir ../run/evaluation_v2/Exp-3

conda run -n MVLM_WLW python evaluation/Exp-1/evaluator.py \
  --run-root ../run/output/pipeline-for-hpc_exp1 \
  --gt-bracs '../analysis/[metadata]dynamicMPP[BRACStest]_v2.2_2607241501.json' \
  --exp2-evaluation-dir ../run/evaluation_v2/Exp-2 \
  --exp3-evaluation-dir ../run/evaluation_v2/Exp-3 \
  --output-dir ../run/evaluation_v2/Exp-1

conda run -n MVLM_WLW python evaluation/Exp-4/evaluator.py \
  --run-root-k3 ../run/output/ABpipeline_chunk3 \
  --run-root-k5 ../run/output/ABpipeline_chunk5 \
  --run-root-k7 ../run/output/ABpipeline_chunk7 \
  --mapping-table ../analysis/Histologic_Type_mappingTable.json \
  --criteria-ref '../analysis/[typeLevel]visualAttrs_v1.2.1_2603241656.json' \
  --relevance-judgments ../analysis/retrieval_judgments_v3.json \
  --output-dir ../run/evaluation_v2/Exp-4

conda run -n MVLM_WLW python evaluation/Exp-5/evaluator.py \
  --run-root ../run/output/Apipeline \
  --report-reference '../analysis/[caseList]WSIReportDecomposed[NAS]_v4.0_2611081806.json' \
  --mapping-table ../analysis/Histologic_Type_mappingTable.json \
  --output-dir ../run/evaluation_v2/Exp-5

conda run -n MVLM_WLW python evaluation/Exp-6/evaluator.py \
  --golden-run-root ../run/output/Dpipeline/goldenDataset_cleaned_v1.0_2603271640 \
  --bracs-roi-run-root ../run/output/Dpipeline/metadata_dynamicMPP_BRACStest__v2.2_2607241501 \
  --golden-ref ../analysis/goldenDataset_cleaned_v1.0_2603271640.json \
  --bracs-ref '../analysis/[metadata]dynamicMPP[BRACStest]_v2.2_2607241501.json' \
  --output-dir ../run/evaluation_v2/Exp-6
```

Exp-4 預設使用 `retrieval_judgments_v3.json`：以 `Histologic_Type_mappingTable.json` 為錨點（對應條目的常用章節 = 2；
對應條目的 Definition／Subtype(s)，或其他條目常用章節中帶鑑別語境提及該診斷 = 1；其餘 = 0），涵蓋六類有檢索的 query（含 PB），
仍為規則初評、未經人工核可。舊版五類 `retrieval_judgments.json`（v2）保留供對照。
Exp-4 judgment 以 `query_key + document_sha256` 為主鍵，`query_key + content_only_sha256` 為 fallback。
`chunk_id` 僅保留追查用途。任何沒有 judgment 的實際檢索內容一律輸出 `missing_judgment`，不會自動給
Grade 0；有檢索的類別 judgment 不完整時，完整 Content Hit、MRR 與 nDCG 為 N/A。

## 修正版指標語意

- Exp-1～3：固定 Top-K 只有在該案所有 submitted ROI 都有有限的 CLEE layer-0 score 時才計算；
  G selectivity 以同案 target/other CER 差值聚合，另保留清楚命名的未配對平均差。
- Exp-4：Retrieval（F）與 Generation（G）分開判定；G 失敗不會抹除有效的 F 檢索結果。所有
  content relevance 指標另要求有檢索的類別完整、人工核可且 K=3/5/7 union pool 已確認。
  Exp-4 評估七類：N 依設計沒有文獻檢索（B 為 `not_applicable`，B macro 只計六類）；C 主要 macro 為七類，
  另發布 `_model_generated`（排除直接複製 reference 的 N）與 `_five_class`（舊版五類）兩種 macro。
- Exp-5：正式 production scope 是 `Histologic_Type`；全 38 DxItems 為交付覆蓋診斷。數值以
  DxItem 與非數值識別欄位獨立配對，分別發布 coverage、unit correctness 與 mm/%/unitless MAE。
- Exp-6：多標籤 consensus 指標名為 `consensus_any_hit`；沒有排序資訊的
  `consensus_top1_hit` 為 N/A。BRACS pseudo-reference 的 `Unable to confirm` 以
  `reference_unverified` 排除主要 agreement 分母。

## 輸出契約

每組實驗都會建立 `evaluation_config.json`、`provenance.json`、`summary.json`、`per_case.csv`、
`per_roi.jsonl`、`per_class.csv`、`metric_details.json`、`evaluation_errors.json`、
`report_zh-TW.md` 與 `figures/summary_metrics.png`。其中：

- `summary.json` 的每個指標都有 aggregation、unit、numerator、denominator、eligible/total N 與
  `null_reason`；N/A 不會用 0 取代。
- `evaluation_errors.json` 保留 missing、invalid、failed 與被排除原因，不會靜默略過不利樣本。
- `provenance.json` 記錄 Git SHA／dirty 狀態、metric version，以及 GT 與 artifact SHA-256。
- Exp-4、5、6 另有規格指定的 query/chunk、DxItem/hospital、image/attribute 明細檔。

原始實作與正式執行驗收見 `../../IMPLEMENTATION_AND_ACCEPTANCE_REPORT_zh-TW.md`；本次靜態審查
修正前後差異見 `../../EVAL_METRIC_CORRECTIONS.md`。

## 測試

```bash
conda run -n MVLM_WLW python -m pytest evaluation/tests -q
```

