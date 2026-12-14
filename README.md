# WLW_GPintegrate

WLW_GPintegrate 是一套用來串接病理報告、醫學文獻與全玻片影像（WSI）的研究型推論框架。
它把五位開發者各自負責的模型整理成一條可重現的批次流程：從病理報告找出診斷項目、檢索相關
文獻、在 WSI 上提出候選 ROI、產生視覺判讀條件，再以影像模型配對與篩選證據。

這個專案採用 contract-first 設計。元件之間不直接 import 對方的研究程式，而是透過版本化 JSON
artifact 交換資料。每個元件都有自己的 Docker image、設定檔與外部資產，整體流程則由
`pipeline/run_pipeline.py` 負責編排。因此，單一元件可以獨立開發與測試，整合時也能清楚追蹤每一步
用了什麼模型、設定與輸入。

2026-10-29 已在 RTX 4090、正式 Docker images、三張真實 MRXS 與完整 `reference/` 外部資產上跑通
production pipeline。每次正式執行的案例、映像、設定與時間會寫入 sibling
`run/output/pipeline/run_manifest.json`，完整過程則保存在 `run/logs/`。

## 快速開始

### 1. 準備目錄

程式庫、外部資產與執行資料必須位於同一層：

```text
lab_24/
├── WLW_GPintegrate/                 # 本程式庫
├── reference/                       # 模型、checkpoint、corpus、template；執行時唯讀
└── run/                             # 輸入、輸出、cache 與 log
    ├── input/pipeline/
    ├── output/
    ├── cache/
    └── logs/
```

正式輸入至少包含：

```text
run/input/pipeline/
├── cases.json                       # 多案例 CaseListInput
└── A_literature.json                # 可由 prepare_literature 產生
```

`cases.json` 的每個 WSI `filepath` 必須是 dataset 根目錄以下的相對路徑，例如
`BRACS/BRACS_WSI/test/.../BRACS_1411.svs`。所有讀取 CaseList 的 pipeline 都要求
`--data-prefix-path`，本機正式資料的 prefix 為
`/media/yasaisen/NAS8/for_research/datasets`，HPC 則為 `/work/misaka13/datasets`。

各元件需要的權重與參照檔放在 `reference/person_a/` 至 `reference/person_e/`。完整檔名、版本、
SHA-256 與授權資訊記錄在各元件的 `external-assets.yaml`；這些大型或受控資產不會被包進 Git 或
Docker image。

### 2. 建立正式文獻 artifact

在專案根目錄執行：

```bash
python pipeline/run_prepare_literature.py
```

production profile 會由 `reference/person_b/rag_database` 建立
`run/input/pipeline/A_literature.json`。若檔案已準備完成且通過 schema，也可以直接進入下一步。

### 3. 執行完整 production pipeline

```bash
python pipeline/run_pipeline.py \
  --data-prefix-path /media/yasaisen/NAS8/for_research/datasets
```

Profile 無參數時預設為 `production`，但 dataset prefix 必須明確提供。Runner 會使用 Docker、唯讀掛載 `/reference`、可寫掛載 `/run`，
逐案執行七個 stage。成功後可在以下位置查看結果：

```text
run/output/pipeline/
├── run_manifest.json
└── cases/
    └── <case_id>/
        ├── case_input.json
        ├── D_dx_pairs.json
        ├── E_rois.json
        ├── F_chunks.json
        ├── G_queries.json
        ├── J_attributes.json
        ├── H_matches.json
        └── I_selected_rois.json
```

完整 stdout/stderr 會另存於 `run/logs/pipeline-production-<timestamp>.log`。`run_manifest.json` 記錄
完成案例、每個 stage 使用的 config、Docker image 與執行時間，是確認一次正式 run 是否完整的第一個入口。

只執行 Person D Visual Attribute Extraction 時，可直接傳入 dynamic metadata 與／或 golden dataset：

```bash
python pipeline/run_Dpipeline.py \
  --input '../analysis/[metadata]dynamicMPP[BRACStest]_v2.2_2607241501.json' \
  --input ../analysis/goldenDataset_cleaned_v1.0_2603271640.json
```

此 runner 固定使用 `wlw/person-d:2.4.0-lab24-production` Docker image 與 GPU，不依賴啟動它的
Python/conda 環境載入 Person D 模型。可用 `WLW_IMAGE_PERSON_D` 覆寫 image。整次 invocation 只啟動
一個 container 並載入一次 CONCH；每個 case 的結果寫至
`run/output/Dpipeline/<input-namespace>/cases/<case_id>/J_attributes.json`。

每次執行時，runner 預設都會重新執行 Person C；即使本次輸出位置已經有
`<artifacts>/cases/<case_id>/E_rois.json`，也不會自動重用。若要明確載入先前的 Person C 結果，使用：

```bash
python pipeline/run_pipeline.py \
  --data-prefix-path /media/yasaisen/NAS8/for_research/datasets \
  --load-interest-pattern-path ../run/output/previous-pipeline
```

載入目錄可採以下任一布局：

```text
<path>/cases/<case_id>/E_rois.json
<path>/<case_id>/E_rois.json
<path>/E_rois.json                 # 本次只執行一個 case 時
```

載入前會確認檔案通過 `E.ROIs` schema、仍是未經下游修改的 Person C 輸出、案例輸入與目前
materialized CaseList 完全相同、Person C 版本及 ROI 模型參數相同，且原始 H&E WSI 不比 E 新。
任何 case 缺檔、同時符合多種布局，或驗證失敗時，pipeline 都會直接報錯中止，不會回退成重跑 Person C。
通過驗證的 E 會複製到本次 artifacts 目錄；`run_manifest.json` 中的該 stage 以
`execution_status: "loaded_existing_artifact"` 標示，並記錄來源、目的路徑、SHA-256 與 producer。

這套行為同時適用於 `run_pipeline.py`、`run_CDEpipeline.py`、`run_CEpipeline.py`；
`run_pipeline_SIF.py` 透過主 runner 也會套用。

此檢查使用 WSI 路徑與修改時間，不會為大型 WSI 額外計算完整 SHA-256；若檔案內容被替換但刻意保留舊的
修改時間，runner 無法只靠現有 E provenance 偵測。

Person D Visual Attribute Extraction 也不會自動重用本次輸出目錄中既有的
`J_attributes.json`。若要明確跳過耗時的 extraction，可將先前完整 pipeline 或 CDE pipeline 的
結果目錄傳給 `--load-visual-attribute-path`：

```bash
python pipeline/run_pipeline.py \
  --data-prefix-path /media/yasaisen/NAS8/for_research/datasets \
  --load-interest-pattern-path ../run/output/previous-pipeline \
  --load-visual-attribute-path ../run/output/previous-pipeline
```

兩個 load 選項可以一起使用，也可以只指定其中一個。只載入 J 時，Person C 仍會照常產生 E；只載入 E
時，Person D extraction 仍會照常執行。J 載入目錄接受：

```text
<path>/cases/<case_id>/J_attributes.json
<path>/<case_id>/J_attributes.json
<path>/J_attributes.json                 # 本次只執行一個 case 時
```

`--load-visual-attribute-path` 適用於 `run_pipeline.py` 與 `run_CDEpipeline.py`。Runner 會在任何
component stage 啟動前，先檢查所有選定 case 都只有一個 J、通過 `J.VisualAttributes` schema、
case 與目前 materialized CaseList 相同、內嵌的 E 仍是未經下游修改的 Person C 輸出，且 Person C/D
版本、ROI 設定、模型、prompt、decision policy 與 vocabulary 均和目前 profile 完全一致。原始 H&E
WSI 若比 J 新，也會拒絕載入。任何缺檔、布局衝突或驗證失敗都會直接中止，不會回退成重跑 Person D。

通過 preflight 的 J 會以原始 bytes 複製到本次 artifacts 目錄；執行到 J stage 時還會確認目前實際 E
與 J 記錄的 E input 完全一致。`run_manifest.json` 會記錄 `load_visual_attribute_path`，並把該 stage
標為 `execution_status: "loaded_existing_artifact"`，同時保存來源、目的路徑、SHA-256 與 producer。
Person D matching 與後續 CLEE 不會跳過，仍使用本次 G 和載入的 J 產生 H、I。

person-d 2.3.2 的 J 可由 person-d 2.4.0 載入：2.4.0 只改 matching，`native.json` 的
`extraction_compatible_producers` 列出抽取完全相同的舊版 producer。

`run_pipeline.py`（及 `run_pipeline_SIF.py`）另有 `--load-condition-path`，從先前完整 pipeline 的結果
目錄載入 Person B 的 `F_chunks.json` 與 Person A 的 `G_queries.json`，跳過 knowledge_retrieval 與
query_generation（含 LLM 條件生成），適合只改 matching 或 CLEE 時重跑：

```bash
python pipeline/run_pipeline.py \
  --data-prefix-path /media/yasaisen/NAS8/for_research/datasets --has-structured-report \
  --load-interest-pattern-path ../run/output/previous-pipeline \
  --load-visual-attribute-path ../run/output/previous-pipeline \
  --load-condition-path ../run/output/previous-pipeline
```

來源目錄必須是 `<path>/cases/<case_id>/` 布局且有 `run_manifest.json`。任何 case 啟動前會先檢查：
每個選定 case 都有 F、G、`case_input.json`、`D_dx_pairs.json`；F/G 通過 schema、case_id 相同、
producer 等於目前 Person B/A config 的 `component_version`；來源 manifest 的 effective chunk 數與
A/B effective config 內容 hash（檔名）相同、`literature_artifact` 相同，且文獻檔不比 F/G 新；同一
executor 時來源 stage 的 image 也必須相同（鏈式載入沿用 `origin_image`）。執行到 F/G stage 時再
確認本次 materialized CaseList input 與 D 和來源完全相同。任何不符都會直接中止，不會回退成重跑。
manifest 記錄 `load_condition_path`，F/G stage 標為 `loaded_existing_artifact` 並保存來源、SHA-256、
producer 與 `origin_image`。

只執行指定案例時，可重複使用 `--case-id`：

```bash
python pipeline/run_pipeline.py \
  --data-prefix-path /media/yasaisen/NAS8/for_research/datasets \
  --case-id S1202317
```

production 預設從 Person B／Person A config 讀取共同的 chunk 數量（目前為 3）。若要在不改寫
config 的情況下進行其他 chunk 數量實驗，可在完整 pipeline 或 AB pipeline 指定：

```bash
python pipeline/run_pipeline.py \
  --data-prefix-path /media/yasaisen/NAS8/for_research/datasets \
  --chunk_num=5
python pipeline/run_ABpipeline.py \
  --data-prefix-path /media/yasaisen/NAS8/for_research/datasets \
  --chunk_num=5
```

Runner 會同步設定 Person B 的 `top_k`、`candidate_k`、`min_chunks`；Person A 的 Query Generation
逐 chunk 處理，會使用 F 中所有 chunk，不需要設定 chunk 數。實際生效的 config 會保存於該次輸出目錄的 `_runtime_configs/`，並記錄在
`run_manifest.json`；CE/CDE pipeline 不使用此參數。`--chunk-num 5` 亦為等價寫法。

Person E production config 的正常值是 `max_roi_dxitem_inputs_per_forward=500`、
`flash_attention_3` 且使用四張 Hopper GPU；34 個 text layers 依 `[0, 11, 11, 12]` 分配。
SDPA 會在長 context 下於 GPU 0 產生二次方大小的 attention mask，因此不是正式 500-ROI
backend。本機只有單卡時，必須同時明確降低 context 並切換單卡模式：

```bash
python pipeline/run_pipeline.py \
  --data-prefix-path /media/yasaisen/NAS8/for_research/datasets \
  --max_roi_dxitem_inputs_per_forward=8 \
  --person-e-pp-num-gpus=1 \
  --person-e-attention-implementation=sdpa
```

Runner 會把有效 Person E config 保存於 `_runtime_configs/` 並掛載進 container；原始 config 不會被改成
單卡或 context 8。正式 `roi_context=500` 不會自動退回單卡模式。

若要把 Person E 留給 HPC，以新的輸出目錄執行：

```bash
python pipeline/run_pipeline.py \
  --data-prefix-path /media/yasaisen/NAS8/for_research/datasets \
  --artifacts ../run/output/pipeline-for-hpc \
  --pass-to-hpc-clee
```

流程會停在 H，產生 `clee_handoff.json`，並拒絕覆蓋既有的 `I_selected_rois.json`。把該結果目錄、
相同的 dataset 相對結構與 Person E reference/SIF 傳至 HPC 後執行：

```bash
python pipeline/run_Epipeline_SIF.py \
  --load-passing-result-path ../run/output/pipeline-for-hpc \
  --data-prefix-path /work/misaka13/datasets
```

E-only runner 只接受由 `--pass-to-hpc-clee` 明確產生、且設定為 500 + PP4 的 handoff，將 I 寫回
各案目錄，並另存 `E_run_manifest.json`。這套 handoff 同樣適用於 `run_CDEpipeline.py` 與
`run_CEpipeline.py`。

## 框架如何運作

整體流程同時處理「文字證據」與「影像證據」，最後在 H、I 階段匯合：

```text
CaseList ─> Person A／報告解析 ─> [D] ─> Person B／文獻檢索 ─> [F] ─> Person A／視覺條件 ─> [G] ─────────────┐
                                                                                                            ├─> Person D／Matching ─> [H] ─┐
CaseList ─> Person C／WSI ROI 提案 ─> [E] ─> Person D／Visual Attribute Extraction ─> [J] ──────────────────┘                                │
                                                                                                                                              ├─> Person E／CLEE ─> [I]
[D] ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

更精確地說：

1. Person A 將原始病理報告拆成結構化診斷項目 D。
2. Person B 依 D 從正式文獻庫檢索相關段落，產生 F。
3. Person A 結合 D 與 F，以逐 chunk 的條件分類器（凍結 Osler-4B + 6 類 head）產生視覺屬性條件 G。
4. Person C 獨立讀取 WSI，以 SEGNET 學生網路（DeepLab v3+，約 1.0 µm/px）分割組織、取出上皮連通區塊，以各區塊的外接矩形作為候選 ROI，產生 E。
5. Person D 對 E 的每個 ROI 執行 CONCH sliding-window 視覺屬性抽取，落盤成 J。
6. Person D 的獨立 matching 程式只讀 J 與 G，以 `positive_non_null_condition_hit` 規則產生 H：至少一個正向條件（Must_True／High_Possibly_True／Low_Possibly_True）命中非虛無選項才通過；只命中 `Absent` 等虛無選項不算（Normal(N) 條件例外），Must_False 不否決。
7. Person E 結合 D 與 H，以 CLEE 決定最後的證據 ROI，產生 I。

`pipeline/run_pipeline.py` 會把多案例輸入拆成單案 artifact；每個 D–J 檔案只包含一個 `case_id`，
避免不同病人的資料在元件邊界混合。`integration/compose.yaml` 則保留單案例的靜態容器拓撲，適合檢查
部署設定與服務間掛載。

## 五個元件

### Person A：報告解析與視覺條件生成

版本：`0.11.2`（report_decompose 加記 `referenceWSI_status`；query generation 與 0.11.1 相同）

Person A 有兩個入口：

- `components.person_a.report_decompose`：將 CaseList 中的病理報告轉成 `D.DxPairs`。
- `components.person_a.query_generation`：結合 D 與 Person B 的 F，產生 `G.VisualAttributeQueries`。

正式 Query Generation 使用凍結的 Osler-4B（固定 revision）逐一編碼每個 F chunk，並把 138 個視覺屬性
選項一次接在 prompt 後；每個選項讀出位置的 hidden state 經訓練好的 6 類 head 判定條件。各 chunk 依
選項取「最確定有提及」的 chunk，P(mentioned) 未達 validation 門檻者保持 `Not_Mentioned`，因此 chunk
數不受限制，每個條件都記錄來源 chunk。支援 IC、DCIS、ADH、FEA、UDH、PB；`Normal(N)` 直接使用
typeLevel 的 Normal 條件；`Others(O)` 等為 `unmapped`。`backend.condition_mode` 預設 `text_grounded`，
可改為對照用的 `hybrid_zsfill`（以 Osler zero-shot readout 補齊未提及選項）。方法與評估見
`research_main_v3/lab_25`，細節見 [Query Generation guide](components/person_a/QUERY_GENERATION_GUIDE.md)。

報告解析採移植自 lab_19 的 VGHTC／CGMH 完整規則解析器，不載入或呼叫語言模型；規則與限制請見
[Person A README](components/person_a/README.md)。

### Person B：文獻準備與檢索

版本：`0.5.1`

Person B 負責兩件事：

- `components.person_b.prepare_literature`：將正式 corpus 正規化成 `A.Literature`。
- `components.person_b.knowledge_retrieval`：依 D 的診斷項目進行 dense retrieval，產生 `F.Chunks`。

目前 production 使用 `reference/person_b/rag_database`、固定的 knowledge base 與 MedEmbed embedding
model；每個有支援的診斷項目（UDH、ADH、DCIS、FEA、IC、PB）預設取 top-3 chunks，交給 Person A
逐 chunk 判定條件；`--chunk_num` 可改變檢索數量。PB 為集合類別，其 query 涵蓋硬化性腺病、
乳管內乳突瘤與腺瘤。

詳細資產與檢索設定請見 [Person B README](components/person_b/README.md)。

### Person C：WSI Interest Pattern 與 ROI 提案

版本：`0.5.0`

Person C 的 `components.person_c.interest_pattern` 直接讀取 WSI，以 SEGNET 學生網路（DeepLab v3+，
checkpoint 位於 `reference/person_c/checkpoint/segnet/`）在約 1.0 µm/px 分割組織類別，將上皮切成連通物件，
填補孔洞並移除被完全包含的框後，以每個物件的最小外接矩形作為 ROI，輸出 `E.ROIs`。ROI JSON 只保存座標、MPP 與
metadata，不把影像像素塞入 artifact；Person D、E 會依 WSI 路徑與 `level0_info` 重建影像區域。

座標規則、硬體需求與演算法限制請見 [Person C README](components/person_c/README.md)。

### Person D：視覺屬性抽取與 Matching

版本：`2.4.0`

Person D 的 `visual_attribute_extraction` 只讀 E，以 WSI 0.5 MPP 讀取 ROI，使用 CONCH 多視角 prompt
ensemble（`decision_policy=ensemble_assessability`；views `global_pad`、`native_s224`、`mpp1_s224`，
448 視窗、stride 224，所有 prompt 平均成 option prototype）對每個 ROI 產生多標籤視覺屬性，輸出並保存
`J.VisualAttributes`（含每個 option 的分數，`Unable to confirm` 也保留在分數中）。獨立的
`matching_filter` 不讀影像或載入模型，只讀 J 與 G，以 `positive_non_null_condition_hit` 規則輸出 `H.MatchedROIs`：
至少一個正向條件（MT/HPT/LPT）命中「非虛無」選項才選入；只命中 `Absent` 等虛無（排除型）選項不算證據，
虛無選項清單見 `reference/person_d/template_ref/visual_attribute_null_options.json`。Normal(N) 條件例外，
任一正向命中即選入。Must_False 不否決。2.4.0 只改 matching，抽取與 2.3.2 相同，可載入 2.3.2 的 J。

production 固定使用 `components/person_d/configs/native.json`，且 `matching.enable=true`；Exp-6 的
`run_Dpipeline.py` 使用 `native.extraction_eval.json`（同一演算法，只差 batch size）。ensemble 模式下
config 的 `window_size`、`stride`、`query_text_mode`、`query_text_idx` 只為相容而保留，不影響抽取。
缺失 MPP 補為 1.0，明確非法值會被拒絕。J/H 的 `reference_versions` 會記錄 checkpoint、prompt hash、
views 與 matching policy。

詳細 mapping 規則請見 [Person D README](components/person_d/README.md)。

### Person E：CLEE 證據選擇

版本：`1.3.0`（可選擇開啟的動態 DxResult anchor，預設關閉；1.2.2：沒有 visual-attribute query 的 DxPair 改記 `no_visual_attribute_query_for_dx_pair`）

Person E 的 `components.person_e.clee` 結合 D 與 H，以正式 CLEE checkpoint 與 label space 為每個合格 ROI
評分，再以 exact 一維 two-medoids（KM2）將分數分為兩群，保留高分群作為最終證據 ROI（無 Top-K 上限、
無 fallback），輸出 `I.CLEESelectedROIs`。

CLEE 只對通過 Person D 且屬於有效診斷空間的 ROI 執行 forward。若沒有合格 ROI，native backend
會明確記錄 `skipped_no_eligible_rois`，而不是偷偷放寬 D 的 matching 或產生假結果。因此，執行成功
不代表每個案例都一定會得到 selected ROI；判讀 I 時應同時查看 `execution_statuses`、計數與每個 ROI
的 `selection_history`。

詳細 KM2 選取規則與執行設定請見 [Person E README](components/person_e/README.md)。

## Artifact 與 Contract

所有元件交換的 JSON 都由 `contracts/schemas/` 驗證。Runner 在讀取輸入與寫出結果時都會檢查
contract 名稱、schema version、必要欄位及多輸入的 `case_id` 一致性。

| 代號 | Contract | 用途 |
|---|---|---|
| A | `A.Literature@2.0` | 正規化文獻與 sections |
| B | `B.ReportTables@1.0` | 上游報告表格 manifest；目前主 pipeline 從 CaseList 開始 |
| C | 無獨立 canonical artifact | 保留代號，尚未定義交換格式 |
| D | `D.DxPairs@2.0` | 結構化診斷項目 |
| E | `E.ROIs@2.0` | WSI 候選 ROI 與座標 |
| F | `F.Chunks@2.0` | 文獻檢索結果 |
| G | `G.VisualAttributeQueries@2.0` | 診斷對應的視覺屬性條件 |
| H | `H.MatchedROIs@2.0` | 視覺屬性分數與 matching 結果 |
| I | `I.CLEESelectedROIs@2.0` | CLEE 最終選擇結果 |

框架另定義 `CaseListInput@1.0` 作為 multi-case runner 的入口。若要修改元件間欄位或語意，應先更新
schema 與 canonical example，再同步上下游；不要只在 producer 中增加未宣告欄位。
CaseList case 可帶選配 `structured_report`；一般 pipeline 會忽略並在 component handoff 前移除它，
只有 `--has-structured-report` 模式會明確讀取該欄位。此模式適用於完整、AB、CDE 與 CE runners。
CaseList 載入時會忽略 stain 過濾後留下的空 block，並依每個 case 內既有的 block/stain 順序將
`stain_id` 正規化為 `stain-000001`、`stain-000002`……；輸入的 ID 保留在選配欄位
`original_stain_id`。若 structured report 已有 `referenceWSI`，載入器會同步重映射其 ID。

## Production 與 Example Profiles

### Production

production 是無參數預設，會檢查各 config 是否真的是正式模式：

| Stage | Production config | 模式 |
|---|---|---|
| Report Decompose | `person_a/configs/report_decompose.default.json` | lab_19 deterministic rules |
| Interest Pattern | `person_c/configs/region_proposal.json` | SEGNET epithelium region proposal |
| Knowledge Retrieval | `person_b/configs/dense.default.json` | dense retrieval |
| Query Generation | `person_a/configs/query_generation.production.json` | chunkwise condition classifier（Osler-4B）、single GPU |
| Visual Filter | `person_d/configs/native.json` | CONCH sliding-window、matching enabled |
| CLEE | `person_e/configs/native.json` | native CLEE（exact 1D two-medoids） |

production 強制使用 Docker executor。缺少 config、外部資產、CUDA、WSI、模型 digest 不符或輸出不合
schema 時，程序會以 non-zero exit code 停止，不會把失敗案例寫進完成 manifest。

### Example

Example profile 用合成資料檢查 contract 與編排，不載入正式模型：

```bash
mkdir -p ../run/input/pipeline
cp integration/fixtures/input/cases.example.json ../run/input/pipeline/cases.json
python pipeline/run_prepare_literature.py --profile example
python pipeline/run_pipeline.py \
  --profile example \
  --data-prefix-path ../run/input/pipeline
```

這組命令會改寫 sibling `run/input/pipeline/` 的 example artifact；若該目錄已有正式輸入，請先備份或
使用另一份 `run/` 工作目錄。Example 成功只代表 contract 與 runner 可運作，不代表 GPU 模型或正式
資產已驗證。

## Docker Images

Production runner 期待以下 image tags：

```text
wlw/person-a:0.11.2-lab25-production
wlw/person-b:0.5.1-lab25-production
wlw/person-c:0.5.0
wlw/person-d:2.4.0-lab24-production
wlw/person-e:1.3.0-lab24-production
```

可由專案根目錄分別建立：

```bash
docker build -f components/person_a/Dockerfile -t wlw/person-a:0.11.2-lab25-production .
docker build -f components/person_b/Dockerfile -t wlw/person-b:0.5.1-lab25-production .
docker build -f components/person_c/Dockerfile -t wlw/person-c:0.5.0 .
docker build -f components/person_d/Dockerfile -t wlw/person-d:2.4.0-lab24-production .
docker build -f components/person_e/Dockerfile -t wlw/person-e:1.3.0-lab24-production .
```

正式流程需要 NVIDIA Container Toolkit 與可用 CUDA GPU。已驗證環境為 RTX 4090 24 GB、driver
580.178.04、94 GiB RAM；Person C 的實測最低規格以 24 GB VRAM 與 64 GB host RAM budget 為準。
不同 CUDA base image、driver 或較小 GPU 是否可用，應以各元件 README 為準，不能由 example profile
推論。

## 單獨執行元件

所有元件使用一致的 CLI 形式：

```text
python -m <module> --input <input.json> [--input <input2.json>] \
  --output <output.json> --config <config.json>
```

例如單獨執行 Person A Query Generation：

```bash
python -m components.person_a.query_generation \
  --input ../run/output/work/D_dx_pairs.json \
  --input ../run/output/work/F_chunks.json \
  --output ../run/output/work/G_queries.json \
  --config components/person_a/configs/query_generation.production.json
```

多輸入元件會依 artifact contract 辨識輸入，不依命令列順序猜測。直接在主機執行 production 元件時，
主機必須自行具備該元件的全部 Python／CUDA／system dependencies；一般建議使用對應 Docker image。

## 專案結構

```text
WLW_GPintegrate/
├── components/
│   ├── person_a/                    # Report Decompose、Query Generation
│   ├── person_b/                    # Literature Preparation、Retrieval
│   ├── person_c/                    # WSI Interest Pattern、ROI
│   ├── person_d/                    # Visual Attributes、Matching
│   └── person_e/                    # CLEE
├── contracts/
│   ├── schemas/                     # Canonical JSON Schemas
│   ├── runtime.py                   # CLI、讀寫與驗證共用程式
│   └── paths.py                     # repo/reference/run 邊界
├── integration/
│   ├── compose.yaml                 # 單案例容器拓撲
│   └── fixtures/                    # 合成整合資料
├── pipeline/
│   ├── run_prepare_literature.py
│   └── run_pipeline.py
├── tests/                           # Contract 與整合測試
└── README.md                         # 本文件
```

元件內常見的檔案包括：

- `component.yaml`：版本、入口與硬體需求摘要。
- `configs/`：example、production 或其他受控設定。
- `external-assets.yaml`：外部資產、SHA-256、revision 與授權。
- `examples/`：可散布的 canonical fixtures。
- `tests/`：元件測試。
- `PREPARATION.md`：較偏開發／交付面的檢查事項。

## 驗證與測試

執行共用測試：

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
```

驗證 Compose 設定：

```bash
docker compose -f integration/compose.yaml config --quiet
```

各元件另有自己的測試與資產驗證命令。例如 Person C 的完整測試應在其 image 中執行；Person D
測試會核對 prompts 與 CONCH checkpoint digest，並驗證 all-query aggregation、MPP、視窗與
`positive_non_null_condition_hit` matching。

一次 production run 完成後，建議至少確認：

1. `run_manifest.json` 的 `profile` 是 `production`、`executor` 是 `docker`。
2. `completed_cases` 數量與輸入案例相同，每案有七筆 execution records。
3. D–J 的 `producer`、`case_id` 與 `reference_versions` 符合預期。
4. G 的 `reference_versions.chunkwise_condition_generation` 存在，`condition_mode` 符合預期，且 `model_integrity.integrity_verified=true`。
5. J 的 `models_loaded=true`，且 H 記錄 `positive_non_null_condition_hit` matching policy 與 null options hash。
6. I 的 `execution_statuses`、evaluated／selected／skipped 計數與 ROI `selection_history` 一致。

## 結果判讀與限制

- Pipeline exit code 0 表示所有元件與 artifact 都成功完成，不表示每個案例一定有 ROI 通過 D 或 E。
- Person D 可能在模型已實際執行後，因沒有任何 ROI 命中陽性條件（G 沒有陽性條件時必然如此）而選出 0 個 ROI；應查看
  J 的 option/query 分數與 H 的 selection events，不要把合法空結果當成 crash。
- Person E 若收到 0 個 eligible ROI，會合法地回報 `skipped_no_eligible_rois`，不會為了產生非空結果而
  繞過上游門檻。
- Person C 是以 SEGNET 分割上皮的研究型 ROI proposal，ROI 數量與外框大小會隨組織量與上皮連通情形改變。
- 全部輸出都屬研究軟體整合結果，不構成臨床診斷或模型效能認證。

正式案例的實際狀態與各 stage 時間，請以該次執行產生的 `run_manifest.json` 與對應 timestamp log
為準；不要用較早的終端輸出推定最新結果。

## 延伸文件

- [Person A README](components/person_a/README.md)
- [Person B README](components/person_b/README.md)
- [Person C README](components/person_c/README.md)
- [Person D README](components/person_d/README.md)
- [Person E README](components/person_e/README.md)
- [Person A 準備指南](components/person_a/PREPARATION.md)
- [Person B 準備指南](components/person_b/PREPARATION.md)
- [Person C 準備指南](components/person_c/PREPARATION.md)
- [Person D 準備指南](components/person_d/PREPARATION.md)
- [Person E 準備指南](components/person_e/PREPARATION.md)
