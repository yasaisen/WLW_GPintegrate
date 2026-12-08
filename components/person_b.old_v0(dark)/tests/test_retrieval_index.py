from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from components.person_b.retrieval_index import (
    BM25Index,
    INDEX_FORMAT,
    INDEX_VERSION,
    load_archive,
    write_archive,
)
from contracts.paths import RUN_ROOT


WORK = RUN_ROOT / "output/work"
WORK.mkdir(parents=True, exist_ok=True)


class RetrievalIndexTests(unittest.TestCase):
    def _content(self):
        documents = [
            {"index": 0, "section_id": "sec-0", "index_text": "lobular carcinoma"},
            {"index": 1, "section_id": "sec-1", "index_text": "ductal carcinoma"},
        ]
        embeddings = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        bm25 = BM25Index()
        bm25.fit(document["index_text"] for document in documents)
        manifest = {
            "format": INDEX_FORMAT,
            "version": INDEX_VERSION,
            "document_count": 2,
            "embedding_dimension": 2,
        }
        return manifest, documents, embeddings, bm25

    def test_archive_round_trip_preserves_dense_and_sparse_indices(self) -> None:
        with tempfile.TemporaryDirectory(dir=WORK) as directory:
            path = Path(directory) / "test.npz"
            manifest, documents, embeddings, bm25 = self._content()
            write_archive(
                path,
                manifest=manifest,
                documents=documents,
                embeddings=embeddings,
                bm25=bm25,
            )
            loaded_manifest, loaded_documents, dense_index, loaded_bm25 = (
                load_archive(path)
            )
            self.assertEqual(manifest, loaded_manifest)
            self.assertEqual(documents, loaded_documents)
            scores, indices = dense_index.search(
                np.asarray([[1.0, 0.0]], dtype=np.float32), 2
            )
            self.assertEqual([0, 1], indices[0].tolist())
            self.assertEqual([1.0, 0.0], scores[0].tolist())
            self.assertGreater(
                loaded_bm25.scores("lobular")[0],
                loaded_bm25.scores("lobular")[1],
            )

    def test_corrupt_archive_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(dir=WORK) as directory:
            path = Path(directory) / "corrupt.npz"
            path.write_bytes(b"not an npz archive")
            with self.assertRaisesRegex(ValueError, "Cannot load knowledge-base"):
                load_archive(path)


if __name__ == "__main__":
    unittest.main()
