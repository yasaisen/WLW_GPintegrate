# WLW Exp-1～Exp-9 evaluators

所有 evaluator 都只讀 pipeline artifact 與 evaluation reference，不執行模型推論，也不會把
BRACS ROI 座標、ROI DxPair 或 pseudo visual attributes 寫回模型輸入。

## 環境

本機正式執行使用 `MVLM_WLW` conda environment：

```bash
conda run -n MVLM_WLW python -m pip install -r evaluation/requirements.txt
```

以下指令均從 `WLW_GPintegrate` repo 根目錄執行。評估結果放在 sibling `run/evaluation_*/`，不要與
`run/output/` 的 inference artifact 混合。

## 正式執行（結案流程）

結案的完整、可重現流程是 repo 內的兩支腳本（路徑以 `LAB` 等環境變數設定，可直接搬到新的 lab 目錄）：

```bash
# 1. 產生所有 pipeline artifact（依相依順序；可只指定部分 step）
closing/run_closing_pipelines.sh            # exp1 exp2 exp3 exp4 exp5 exp6 exp8mpp localclee1 localclee2 localclee3
# 2. HPC 正式 CLEE：在 HPC 上對 closing_exp{1,2,3} 執行 pipeline/run_Epipeline_SIF.py（可加 --resume）
# 3. 評估 Exp-1～Exp-9
closing/run_closing_eval.sh                 # CLEE_MODE=hpc（預設）讀 closing_exp{1,2,3}
CLEE_MODE=local closing/run_closing_eval.sh Exp-1 Exp-2 Exp-3   # 單卡 context-8 暫定結果
```

| Step | Runner | 輸出（`$LAB/run/output/`） | 說明 |
|---|---|---|---|
| exp1 | `run_pipeline.py` | `closing_exp1` | 完整 pipeline 到 H + HPC handoff；可用 `E_SRC` 載入既有 E |
| exp2 | `run_CDEpipeline.py` | `closing_exp2` | 固定 type-level criteria；E、J 載入自 `closing_exp1`，與 Exp-1 只差 G |
| exp3 | `run_CEpipeline.py` | `closing_exp3` | 無 Person D；E 載入自 `closing_exp1` |
| exp4 | `run_ABpipeline.py` | `closing_exp4_k{3,5,7}` | 7 類各一案，chunk 3/5/7 |
| exp5 | `run_Apipeline.py` | `closing_exp5` | 3348 份 NAS 報告拆解 |
| exp6 | `run_Dpipeline.py` ×2 | `closing_exp6_rep{1,2}` | golden + BRACS ROI 抽取；兩次供 Exp-8 replicate |
| exp8mpp | `prepare_golden_mpp_ablation.py` + `run_Dpipeline.py` | `closing_exp8_mpp` | golden 缺 MPP 補 0.25/0.5/2.0 |
| localclee1–3 | 同 exp1–3，不加 `--pass-to-hpc-clee` | `closing_localclee_exp{1,2,3}` | 單卡 context 8／PP1／SDPA，上游全部載入；不可與 HPC 比較 |

個別 evaluator 的參數見 `closing/run_closing_eval.sh`；Exp-1 需要先有 Exp-2、Exp-3 的評估目錄。
Exp-4 的 `--criteria-ref` 使用 `analysis/` 版 type-level criteria（N 寫作 `Normal Tissue(N)`）；pipeline
（Exp-2）必須使用 `reference/other/` 版（`Normal(N)`），兩者條件內容相同。

### 補充實驗（Exp-7～Exp-9）

- **Exp-7** Person D matching policy 敏感度：只讀 Exp-1/2 的 J、G、H，離線套用多種規則（CLEE 不重跑），
  並檢查重算的 production 規則與 H 完全一致（不一致的 case 標為 `invalid_artifact`）。比較的規則：
  - `positive_non_null_condition_hit`：production（person-d ≥ 2.4.0）。正向條件需命中非虛無選項；
    虛無選項清單見 `reference/person_d/template_ref/visual_attribute_null_options.json`；Normal(N) 例外。
  - `positive_non_normal_condition_hit`：候選 (b)，所有 meta `normal` 選項都不作為選入證據。
  - `tiered_normal_condition_hit`：候選 (c)，normal 非虛無選項需 MT/HPT 才算，LPT 不算。
  - `any_positive_condition_hit`（2.3.1–2.3.2）、`positive_hit_and_no_must_false`、
    `strict_must_true_and_must_false`（2.3.0）、`no_filter`（對照）。
  另輸出 production score 的門檻曲線（僅描述性）。
- **Exp-8** Person D 重現性（兩次抽取的 J 必須完全一致）與 golden 缺 MPP 補值的敏感度（image 層 paired bootstrap）。
- **Exp-9** 各 stage 時間成本與完成／跳過統計，只讀 manifest；`passed_to_hpc_pending` 不算完成。

`--label-map`（Exp-6、Exp-8）已棄用：預設不使用 alias，只做精確比對、再做不分大小寫比對。舊的
`criteria_label_map.json` 的四個 alias 未出現在任何 golden／BRACS reference 或 J 標籤中，使用與不使用的 Exp-6
結果逐筆相同；要重現歷史評估時仍可明確指定。

### 旗標與補充指標

- Exp-4 `--accept-unverified-judgments`：judgment 未經人工核可時仍發布內容 Hit/MRR/nDCG，並在 summary
  `judgment_status.content_metric_release_mode=accepted_unverified_judgments` 與報告中明確標示；未加旗標時維持 N/A。
- Exp-1～3 每案輸出 `stage_attribution_{0.1,0.5}`（`f_miss`／`g_drop`／`h_miss`／`hit`），Exp-1 的
  `framework_comparison.json` 另有 `per_case_stage_attribution` 逐案對照表。
- Exp-6 另發布 `*_hit_at_k_nontrivial`（排除排序選項數 ≤ K、必然命中的欄位）與
  `*_missing_as_zero`／`missing_prediction_fields`（缺預測視為 0，避免部分執行墊高分數）。
- Exp-5 數值指標改名為 `A.all_reference_dxitems_numeric_*`：production 只輸出 Histologic_Type，這些是交付覆蓋診斷。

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

## v1.2 補充指標（`wlw_eval_v1.2`）

v1.2 只新增指標，v1.1 既有指標的定義、數值與 per-case 欄位完全不變（新欄位附加在 `per_case.csv` 尾端；
Exp-1～3 的新 aggregate 由 `_supplementary_evidence_metrics` 另行計算，不進入 `_aggregate_evidence_metrics`，
故 fairness 離線腳本的 aggregation regression 不受影響）。所有新指標同樣具備 aggregation、unit、numerator、
denominator、eligible/total N 與 `null_reason`；N/A 不以 0 取代。標示 CI 者為 case 層 percentile bootstrap
（B = 5000、seed 20261204）。

**字母對照**：summary key 沿用 metric code。`F.*` = 候選集合（pipeline stage E，`E_rois.json`）；
`G.*` = matching 保留集合（pipeline stage H，`H_matches.json` selected）；`H.*` = CLEE 選出集合（pipeline stage I，
`I_selected_rois.json` selected）。對照表亦寫在 `metric_details.supplementary_v1_2.stage_code_meaning`。

### Exp-1／2／3：CaseHit 對 overlap 量測的敏感度

- 名稱：`{F,G,H}.case_hit_single_{iogt,iop,iou}_{0_1,0_5}`（G 只在 Exp-1／2；`H.case_hit_single_iogt_*` 為既有主要
  指標，不重複產生）。per-case 欄位 `{f,g,h}_case_hit_single_{iogt,iop,iou}_{0.1,0.5}`。
- 定義：該 stage 集合中是否存在單一 ROI P 與某一 target reference R 使 measure(P, R) ≥ τ。
  IoGT = |P∩R|/|R|、IoP = |P∩R|/|P|、IoU = |P∩R|/|P∪R|。資格與既有 CaseHit 相同（`evaluated` case；
  stage 集合為空 = 觀察到的 0）。聚合為 case macro，numerator = 命中案數，附 bootstrap CI。
- 解讀：IoGT 偏好大框（大框包住 GT 即命中），IoP 偏好小框（小框落在 GT 內即命中），IoU 兩者皆罰。
  三者結論一致才代表結果不受 overlap 定義左右；IoP 對很小的候選極寬鬆，不可單獨作為命中證據。

### Exp-1／2：matching filter 效率與 H|F、H|G 保留率

- `G.target_filter_efficiency`、`G.other_filter_efficiency`（unit = ratio，case macro + CI）；per-case
  `g_target_filter_efficiency`、`g_other_filter_efficiency`。
  定義：keep_rate = |G| / |F|（即既有 `candidate_retention_g`，不另立欄位）；efficiency = 既有 CER
  （`cer_g_given_f_target`／`_other`）÷ keep_rate。keep_rate = 0 或未定義、或 CER 未定義（F 對該類 reference
  覆蓋為 0、無 other-class reference）時為 N/A。
  解讀：> 1 表示 filter 保留的 target 覆蓋比例高於保留的候選數比例（依數量隨機刪減的期望約為 1）；
  target 明顯大於 other 才代表有類別選擇性。keep_rate 很小時比值易放大，請同時看
  `metric_details.supplementary_v1_2.filter_efficiency_distribution` 的中位數與分位數。
- `H.target_coverage_retention_given_f`（Exp-1／2／3）、`H.target_coverage_retention_given_g`（Exp-1／2），
  case macro + CI：既有 per-case `h_retention_given_f` = target Cov_H ÷ target Cov_F、`h_retention_given_g`
  = target Cov_H ÷ target Cov_G 的案平均（分母為 0 的案 N/A）。注意這是「target reference 覆蓋率」的保留比，
  不是 ROI 數量比，也不是 case hit 的保留。
- `H.pooled_target_coverage_retention_given_{f,g}`：Σ target Cov_H ÷ Σ target Cov_F（或 Cov_G），對全部 target
  reference 加總（與 `G.pooled_target_cer_given_f` 同法），較接近 spec H.3 的 R_H/R_F；大案權重較高，與案平均不同。

### Exp-1／2／3：候選預算／範圍（描述性；E 沒有排序）

- `F.candidate_area_fraction_of_slide`（aggregation `case_macro_descriptive`，附 CI）；per-case
  `f_candidate_area_fraction_of_slide`、`f_candidate_union_area_level0`、`f_slide_area_level0`、
  `f_slide_dimension_method`、`f_slide_dimension_relative_spread`。
  定義：E 候選 level-0 幾何 union 面積 ÷ slide level-0 面積（W × H）。Slide 尺寸由 metadata 推得，不開 WSI：
  每個 ROI 以 `level0_info.xywh` 的寬高除以 `level0_info.cxcywh`（對 slide 正規化）的寬高，取該 WSI 所有 E 候選的
  中位數；E 無可用值時改用同一 WSI 的 BRACS reference ROI。`relative_spread` 為各 ROI 估計值的相對極差（QC）。
  解讀：候選佔整張 slide 外框的比例，分母包含玻片背景，**不是 tissue ratio**；真正的組織比例需要由 WSI 產生
  tissue mask，不在本評估範圍。
- 覆蓋—預算曲線：`F.area_ordered_budget_target_coverage_top{1,5,10,20,50,all}`（aggregation
  `case_macro_descriptive_area_ordered_no_ranking`，附 CI）與額外檔 `candidate_budget_curve.csv`
  （每個 k 的 eligible 案數、平均／中位 target 覆蓋、CI、平均保留候選數、候選數不足 k 的案數、平均 slide 面積比例）。
  定義：每案只保留面積最大的 k 個候選（面積遞減，同面積依 roi_id），計算 target reference 的 union 覆蓋（與
  `coverage_f_target` 同法）後取案平均；候選不足 k 的案保留全部候選並計數。`all` 等於 `F.macro_target_coverage`。
  解讀：**依面積排序、僅為描述；E 沒有排序**，曲線只說明 target 覆蓋集中在大候選或分散於大量小候選，
  不可當作 ranking 品質或 Top-K 效能。
- 所有描述性指標列於 `metric_details.supplementary_v1_2.descriptive_only_metrics`。

### Exp-6（與 Exp-8）：J option score 不確定度（描述性）

- 每個 `evaluated` 欄位、每個模型（PLIP／CONCH）由 `J_attributes.json` 的
  `visualAttrs_info.models.<MODEL>.<category>.<attribute>.scores` 計算：p_i = s_i / Σs（含 Unable to confirm），
  normalized entropy = −Σ p_i ln p_i ／ ln n，margin = p(1) − p(2)。per-field 欄位
  `<model>_score_normalized_entropy`、`<model>_score_margin_top1_top2`、`<model>_score_uncertainty_null_reason`
  （`missing_score_data`、`fewer_than_two_scored_options`、`negative_or_zero_score_mass`，不合格欄位不計入）。
- Summary（golden = `D.*`，BRACS = `I.*`）：`<code>.<model>_score_normalized_entropy_mean`、
  `<code>.<model>_score_margin_top1_top2_mean`（`evaluated_field_mean_descriptive`）；
  margin 三分位分層 `<code>.<model>_hit_at_1_margin_tertile_{low,mid,high}` 與
  `<code>.final_output_any_hit_<model>_margin_tertile_{low,mid,high}`（numerator／denominator 為欄位數）。
  切點為該資料集 × 模型合格欄位 margin 的 1/3、2/3 分位（numpy linear），low ≤ q1/3 < mid ≤ q2/3 < high；
  切點與不合格原因計數記於 `metric_details.score_uncertainty`，分層明細於額外檔 `score_uncertainty_strata.csv`。
  person-d 2.4.0 只有 CONCH，PLIP 相關項為 N/A（`missing_score_data`）。
- 解讀：entropy 越低、margin 越大代表模型越「確定」；若 high-margin 層的 hit@1 明顯高於 low-margin 層，
  表示分數具校準意義，可作為放棄／人工複核的依據。欄位非獨立樣本，故不附 CI，只作描述。
- Exp-8 的每個 MPP variant 另複製 `mpp.<variant>.D.conch_score_{normalized_entropy,margin_top1_top2}_mean`，
  用於觀察補值 MPP 對分數確定度的影響（不做 paired bootstrap）。

### 未實作

- Exp-4 的 case-weighted 平均：Exp-4 每類恰好一個代表案例，case-weighted 平均與既有的類別 macro 數學上相同，
  故不另外輸出。
- Tissue ratio（候選佔組織面積比例）：需要由 WSI 產生 tissue mask，超出只讀 artifact 的評估範圍。

## 輸出契約

每組實驗都會建立 `evaluation_config.json`、`provenance.json`、`summary.json`、`per_case.csv`、
`per_roi.jsonl`、`per_class.csv`、`metric_details.json`、`evaluation_errors.json`、
`report_zh-TW.md` 與 `figures/summary_metrics.png`。其中：

- `summary.json` 的每個指標都有 aggregation、unit、numerator、denominator、eligible/total N 與
  `null_reason`；N/A 不會用 0 取代。
- `evaluation_errors.json` 保留 missing、invalid、failed 與被排除原因，不會靜默略過不利樣本。
- `provenance.json` 記錄 Git SHA／dirty 狀態、metric version，以及 GT 與 artifact SHA-256。
- Exp-4、5、6 另有規格指定的 query/chunk、DxItem/hospital、image/attribute 明細檔。
- v1.2 起 Exp-1／2／3 另有 `candidate_budget_curve.csv`，Exp-6 另有 `score_uncertainty_strata.csv`（見上節）。

原始實作與正式執行驗收見 `../../IMPLEMENTATION_AND_ACCEPTANCE_REPORT_zh-TW.md`；本次靜態審查
修正前後差異見 `../../EVAL_METRIC_CORRECTIONS.md`。

## 測試

```bash
conda run -n MVLM_WLW python -m pytest evaluation/tests -q
```

