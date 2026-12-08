# 乙：準備與交付

乙負責 `literature corpus -> A.Literature` 與 `A + D -> F.Chunks`。

## 路徑規則

- corpus、embedding model 與知識庫路徑只由 Person B configs 管理。
- 本版 corpus `cleanSections_metaList_2511250157.json`、ModernPubMedBERT 與衍生的
  `RAG_kb_2511250157_ModernPubMedBERT.npz` 均放在 sibling
  `reference/person_b/checkpoint/`。
- A/D/F runtime artifacts 放在 sibling `run/`；可版本化的衍生知識庫放在
  `reference/person_b/checkpoint/`，供 runtime 唯讀載入。

`prepare_literature` 不接受 `--source`，避免 runtime CLI 另設一套 reference path。A 必須保留
literature/section stable IDs 與 corpus digest；F 必須能追回 `dx_pair_id`、`literature_id`、
`section_id`。

章節白名單、排除的文獻 level/title、`max_tokens`、batch size 與 BM25 參數均在
`prepare_literature.default.json`。runtime 的 retrieval mode、`top_k`、candidate pool、query token
上限與 hybrid 權重在 `default.json`。知識庫以 SentenceTransformers 建立 normalized embeddings、
FAISS `IndexFlatIP` dense index 與 BM25 sparse index；runtime 不會由 A 臨時重建索引。

## 驗證

```bash
python pipeline/run_prepare_literature.py

python pipeline/run_pipeline.py
python -m unittest discover -s tests -v
```

Container image 不得包含 corpus、index、credential 或大型 checkpoint。
