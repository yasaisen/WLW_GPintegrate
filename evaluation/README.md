# WLW Exp-1～Exp-6 evaluators

所有 evaluator 都只讀 pipeline artifact 與 evaluation reference，不執行模型推論，也不會把
BRACS ROI 座標、ROI DxPair 或 pseudo visual attributes 寫回模型輸入。

## 環境

本機正式執行使用 `MVLM_WLW` conda environment：

```bash
conda run -n MVLM_WLW python -m pip install -r evaluation/requirements.txt
```

以下指令均從 `WLW_GPintegrate` repo 根目錄執行。結果建議放在 sibling `run/evaluation/`，不要與
`run/output/` 的 inference artifact 混合。

## 正式執行

```bash
conda run -n MVLM_WLW python evaluation/Exp-2/evaluator.py \
  --run-root ../run/output/pipeline-for-hpc_exp2 \
  --gt-bracs '../analysis/[metadata]dynamicMPP[BRACStest]_v2.2_2607241501.json' \
  --output-dir ../run/evaluation/Exp-2

conda run -n MVLM_WLW python evaluation/Exp-3/evaluator.py \
  --run-root ../run/output/pipeline-for-hpc_exp3 \
  --gt-bracs '../analysis/[metadata]dynamicMPP[BRACStest]_v2.2_2607241501.json' \
  --output-dir ../run/evaluation/Exp-3

conda run -n MVLM_WLW python evaluation/Exp-1/evaluator.py \
  --run-root ../run/output/pipeline-for-hpc_exp1 \
  --gt-bracs '../analysis/[metadata]dynamicMPP[BRACStest]_v2.2_2607241501.json' \
  --exp2-evaluation-dir ../run/evaluation/Exp-2 \
  --exp3-evaluation-dir ../run/evaluation/Exp-3 \
  --output-dir ../run/evaluation/Exp-1

conda run -n MVLM_WLW python evaluation/Exp-4/evaluator.py \
  --run-root-k3 ../run/output/ABpipeline_chunk3 \
  --run-root-k5 ../run/output/ABpipeline_chunk5 \
  --run-root-k7 ../run/output/ABpipeline_chunk7 \
  --mapping-table ../analysis/Histologic_Type_mappingTable.json \
  --criteria-ref '../analysis/[typeLevel]visualAttrs_v1.2.1_2603241656.json' \
  --relevance-judgments ../analysis/retrieval_judgments.json \
  --output-dir ../run/evaluation/Exp-4

conda run -n MVLM_WLW python evaluation/Exp-5/evaluator.py \
  --run-root ../run/output/Apipeline \
  --report-reference '../analysis/[caseList]WSIReportDecomposed[NAS]_v4.0_2611081806.json' \
  --mapping-table ../analysis/Histologic_Type_mappingTable.json \
  --output-dir ../run/evaluation/Exp-5

conda run -n MVLM_WLW python evaluation/Exp-6/evaluator.py \
  --golden-run-root ../run/output/Dpipeline/goldenDataset_cleaned_v1.0_2603271640 \
  --bracs-roi-run-root ../run/output/Dpipeline/metadata_dynamicMPP_BRACStest__v2.2_2607241501 \
  --golden-ref ../analysis/goldenDataset_cleaned_v1.0_2603271640.json \
  --bracs-ref '../analysis/[metadata]dynamicMPP[BRACStest]_v2.2_2607241501.json' \
  --output-dir ../run/evaluation/Exp-6
```

Exp-4 judgment 以 `query_key + document_sha256` 為主鍵，`query_key + content_only_sha256` 為 fallback。
`chunk_id` 僅保留追查用途。任何沒有 judgment 的實際檢索內容一律輸出 `missing_judgment`，不會自動給
Grade 0；五類 judgment 不完整時，完整 Content Hit、MRR 與 nDCG 為 N/A。

## 輸出契約

每組實驗都會建立 `evaluation_config.json`、`provenance.json`、`summary.json`、`per_case.csv`、
`per_roi.jsonl`、`per_class.csv`、`metric_details.json`、`evaluation_errors.json`、
`report_zh-TW.md` 與 `figures/summary_metrics.png`。其中：

- `summary.json` 的每個指標都有 aggregation、unit、numerator、denominator、eligible/total N 與
  `null_reason`；N/A 不會用 0 取代。
- `evaluation_errors.json` 保留 missing、invalid、failed 與被排除原因，不會靜默略過不利樣本。
- `provenance.json` 記錄 Git SHA／dirty 狀態、metric version，以及 GT 與 artifact SHA-256。
- Exp-4、5、6 另有規格指定的 query/chunk、DxItem/hospital、image/attribute 明細檔。

完整實作與正式執行驗收見 `evaluation/IMPLEMENTATION_AND_ACCEPTANCE_REPORT_zh-TW.md`。

## 測試

```bash
conda run -n MVLM_WLW python -m pytest evaluation/tests -q
```

