# 丁（Person D）：Visual Attribute Extraction 與 Matching 準備

Person D 由兩個獨立程式組成。Extraction 不讀 G，也不做 matching；matching 不讀影像，也不載入
PLIP／CONCH。兩者以落盤的 `J_attributes.json` 作為正式邊界。

## 1. Contract 與 entrypoint

| Entrypoint | Input | Output |
|---|---|---|
| `components.person_d.visual_attribute_extraction` | `[E] E.ROIs@2.0` | `[J] J.VisualAttributes@2.0` |
| `components.person_d.matching_filter` | `[J] J.VisualAttributes@2.0` + `[G] G.VisualAttributeQueries@2.0` | `[H] H.MatchedROIs@2.0` |

Canonical schemas：

- `contracts/schemas/E_rois.schema.json`
- `contracts/schemas/J_attributes.schema.json`
- `contracts/schemas/G_visual_attribute_queries.schema.json`
- `contracts/schemas/H_matched_rois.schema.json`
- `contracts/schemas/metadata_case_payload.schema.json`

## 2. J.VisualAttributes 要求

J 必須保留 E 的 case、block、stain、ROI、geometry、`DxPair` 與既有
`selection_history`，不得重編 `roi_id`。每個 native ROI 需包含：

```json
{
  "visualAttrs": {
    "<category>": {"<attribute>": ["<PLIP/CONCH consensus label>"]}
  },
  "visualAttrs_info": {
    "status": "extracted",
    "backend": "plip+conch",
    "producer": "person-d/visual-attributes:<version>",
    "models": {
      "PLIP": {
        "<category>": {
          "<attribute>": {
            "prediction": "<label or labels>",
            "decision": {
              "best_scored_option": "<option>",
              "best_scored_similarity": 0.0,
              "threshold": 0.0,
              "comparison": ">=",
              "fallback_used": false,
              "fallback_label": null
            },
            "scores": {"<every option>": 0.0}
          }
        }
      },
      "CONCH": {"<same complete structure>": {}}
    }
  }
}
```

Extraction 對 E 中每一個 ROI 執行一次，不依賴 reference WSI、G query 或 criteria 是否 mapped。
空 ROI case 可輸出 J 且不載入模型。Example mode 以 `status: skipped` 產生 contract stub。

## 3. Matching 要求

Matching 只使用 J 已序列化的 `visualAttrs`、PLIP／CONCH predictions 與 extraction vocabulary，並以
G 的 `diagnosticCriteria` 產生 H。H 保留所有 J ROI，追加
`visual_attributes_matching_filter` event；完整 audit key 為
`case_id + stain_id + roi_id + dx_pair_id + query_id`。

固定六分類規則：

| Condition | 結果 |
|---|---|
| `Must_True` | 通過 |
| `Must_False` | 不通過 |
| `High_Possibly_True` | 通過 |
| `Low_Possibly_True` | 通過 |
| `Negligible` | 不通過 |
| `Not_Mentioned` | 不通過 |

任一模型命中至少 `min_evaluated_attributes` 個通過 condition 即 selected。非通過 condition 不會
否決另一個通過命中。模型一致性、Must gate、unreachable option 與歷史 score 僅供稽核，且沒有其他
可選 matching 策略。

Matching 邊界必須檢查 J/G `case_id`、`data_mode`、stain set、`referenceWSI`、query/dx linkage、
criteria version，以及 ROI geometry。錯誤時 non-zero exit，且不得留下部分 H。

## 4. CLI

```bash
python -m components.person_d.visual_attribute_extraction \
  --input ../run/output/work/E_rois.json \
  --output ../run/output/work/J_attributes.json \
  --config components/person_d/configs/native.json

python -m components.person_d.matching_filter \
  --input ../run/output/work/J_attributes.json \
  --input ../run/output/work/G_queries.json \
  --output ../run/output/work/H_matches.json \
  --config components/person_d/configs/native.json
```

## 5. 打包與資產

```text
WLW_GPintegrate/components/person_d/       # 程式、config、tests、examples
reference/person_d/checkpoint/             # PLIP／CONCH checkpoint
reference/person_d/template_ref/           # prompt、vocabulary、label map、few-shot examples
run/output/pipeline/cases/<case_id>/        # E、G、J、H artifacts
run/cache/person_d/                         # 可刪除 cache
```

權重與 reference assets 不得 COPY 進 image。`external-assets.yaml` 與 native configs 必須固定 revision、
SHA-256、license 與 logical path。Extraction image 預設 entrypoint 是 extraction；matching 使用同一 image
但以 `python -m components.person_d.matching_filter` 覆寫 entrypoint，且不需 GPU。

## 6. Canonical examples

```text
components/person_d/examples/
├── E_rois.valid.json
├── E_rois.empty.valid.json
├── G_queries.valid.json
├── J_attributes.expected.json
├── J_attributes.empty.expected.json
├── H_matches.expected.json
├── H_matches.empty.expected.json
├── H_matches.native.structure.json
├── synthetic_slide.tiff
└── README.md
```

Example 與 native-empty J/H 需逐內容比對；native model run 的相似度可能受浮點差異影響，使用
`check_native_structure.py` 驗證結構、linkage 與固定 condition allowlist。

## 7. 提交檢查

- [ ] J 通過 schema，包含所有 E ROI、完整 PLIP／CONCH prediction、decision 與 option scores。
- [ ] H 通過 schema，包含所有 J ROI，且 matching event 可稽核。
- [ ] Extraction 測試證明不讀 G、所有 ROI 各抽取一次、空 ROI 不載入模型。
- [ ] Matching 測試證明不讀影像／不載入模型，並覆蓋六分類規則。
- [ ] E/J/G identity、geometry、query、referenceWSI linkage均有 boundary test。
- [ ] Full、CDE、Docker Compose 與 SIF pipeline 都落盤 `J_attributes.json`。
- [ ] Checkpoint/template 僅放 `reference/person_d/`；WSI、cache、run artifacts 不提交。
