# Person B: literature preparation and retrieval

Person B owns the independent literature preparation step and the case-level retrieval step:

```text
configured corpus + ModernPubMedBERT -> A.Literature + persistent FAISS/BM25 index
A.Literature + D.DxPairs + persistent index -> F.Chunks
```

All external paths are declared in `configs/*.json`. The preparation config controls the section-title
whitelist, excluded hierarchy levels/titles, token limit, embedding batch size, and BM25 parameters. The
retrieval config controls dense/sparse/hybrid mode, query token limit, candidate count, final `top_k`, and
hybrid weights.

Build the knowledge base before running the main pipeline:

```bash
conda run -n MVLM_WLW python pipeline/run_prepare_literature.py
```

The runner writes `A.Literature` below sibling `run/` and the configured `.npz` index below sibling
`reference/person_b/checkpoint/`. The index contains a serialized FAISS `IndexFlatIP`, BM25 statistics,
section metadata, and a manifest tying it to the exact corpus, model, and preparation settings.

Run retrieval directly with:

```bash
python -m components.person_b.knowledge_retrieval \
  --input ../run/input/pipeline/A_literature.json \
  --input ../run/output/pipeline/cases/case-001/D_dx_pairs.json \
  --output ../run/output/pipeline/cases/case-001/F_chunks.json \
  --config components/person_b/configs/default.json
```

Runtime rejects a missing/corrupt index, a corpus digest mismatch, stale section linkage, or a different
embedding checkpoint. It never falls back to rebuilding an index or searching another host path.
