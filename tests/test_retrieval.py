import os
import sys
import unittest
from langchain_core.documents import Document

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import retrieval


class _FakeBM25:
    def __init__(self, docs):
        self._docs = docs
        self.k = 6

    def invoke(self, _query):
        return self._docs[: self.k]


class _FakeFAISS:
    def __init__(self, docs_with_scores):
        self._docs_with_scores = docs_with_scores

    def similarity_search_with_score(self, _query, k=6):
        return self._docs_with_scores[:k]


class _FakeCrossEncoder:
    def predict(self, pairs):
        # Return higher logits for chunks mentioning "FAISS_WINNER" than "BM25_WINNER"
        logits = []
        for _q, content in pairs:
            if "BM25_ONLY" in content:
                logits.append(4.0)
            elif "FAISS_ONLY" in content:
                logits.append(3.5)
            else:
                logits.append(0.0)
        return logits


class TestRetrievalModule(unittest.TestCase):
    def test_bm25_tokenize_and_sigmoid(self):
        self.assertEqual(retrieval.bm25_tokenize("TLS 1.3, PKCE!"), ["tls", "1", "3", "pkce"])
        self.assertAlmostEqual(retrieval.sigmoid(0.0), 0.5, places=6)
        self.assertGreater(retrieval.sigmoid(10.0), 0.999)
        self.assertLess(retrieval.sigmoid(-100.0), 1e-10)

    def test_strip_think_tags(self):
        self.assertEqual(retrieval.strip_think_tags("<think>reasoning</think>\nFinal answer"), "Final answer")
        self.assertEqual(retrieval.strip_think_tags("Answer<think>unclosed"), "Answer")
        with self.assertRaises(ValueError):
            retrieval.strip_think_tags("<think>only reasoning</think>")

    def test_stream_without_think_tags_handles_split_chunks(self):
        stream = ["<thi", "nk>secret ", "thoughts</th", "ink>\n\nHello ", "world!"]
        self.assertEqual("".join(retrieval.stream_without_think_tags(stream)), "Hello world!")

        unclosed = ["Visible ", "<think>hidden forever", " more hidden"]
        self.assertEqual("".join(retrieval.stream_without_think_tags(unclosed)), "Visible ")

    def test_is_not_found_response_strict_matching(self):
        for sentinel in ("NOT_FOUND", "  `NOT_FOUND`  ", "**NOT_FOUND.**", '"not_found"'):
            self.assertTrue(retrieval.is_not_found_response(sentinel))
        self.assertFalse(
            retrieval.is_not_found_response(
                "The API returns HTTP 404 NOT_FOUND when a resource is missing [Source: api.pdf, ID: api#1]."
            )
        )

    def test_weighted_rrf_excludes_zero_weight_retriever(self):
        bm25_doc = Document(page_content="BM25 doc", metadata={"chunk_id": "bm#1"})
        faiss_doc = Document(page_content="FAISS doc", metadata={"chunk_id": "fa#1"})

        pure_faiss = retrieval.weighted_rrf([bm25_doc], [faiss_doc], dense_weight=1.0)
        self.assertEqual([d.metadata["chunk_id"] for d, _ in pure_faiss], ["fa#1"])

        pure_bm25 = retrieval.weighted_rrf([bm25_doc], [faiss_doc], dense_weight=0.0)
        self.assertEqual([d.metadata["chunk_id"] for d, _ in pure_bm25], ["bm#1"])

    def test_retrieve_and_rerank_respects_dense_weight_with_reranker_on(self):
        bm_docs = [Document(page_content=f"BM25_ONLY {i}", metadata={"chunk_id": f"bm#{i}"}) for i in range(1, 4)]
        fa_docs = [(Document(page_content=f"FAISS_ONLY {i}", metadata={"chunk_id": f"fa#{i}"}), 0.1 * i) for i in range(1, 4)]

        res_faiss = retrieval.retrieve_and_rerank(
            query="test",
            bm25_ret=_FakeBM25(bm_docs),
            faiss_db=_FakeFAISS(fa_docs),
            dense_weight=1.0,
            top_k=3,
            context_k=2,
            use_reranker=True,
            cross_encoder=_FakeCrossEncoder(),
        )
        res_bm25 = retrieval.retrieve_and_rerank(
            query="test",
            bm25_ret=_FakeBM25(bm_docs),
            faiss_db=_FakeFAISS(fa_docs),
            dense_weight=0.0,
            top_k=3,
            context_k=2,
            use_reranker=True,
            cross_encoder=_FakeCrossEncoder(),
        )

        self.assertTrue(all(s["doc"].metadata["chunk_id"].startswith("fa#") for s in res_faiss["scored_chunks"]))
        self.assertTrue(all(s["doc"].metadata["chunk_id"].startswith("bm#") for s in res_bm25["scored_chunks"]))
        self.assertIn("retrieval_ms", res_faiss)
        self.assertIn("rerank_ms", res_faiss)

    def test_validate_citations_edge_cases(self):
        retrieved = ["ACME_Arch-p1#chunk-1", "Q1_Q2_Final.pdf-p1#chunk-2"]

        # Standard and backtick-wrapped IDs pass
        valid, invalid = retrieval.validate_citations(
            "OAuth 2.0 [Source: ACME.pdf, ID: `ACME_Arch-p1#chunk-1`] and pipe [Source: Q1.pdf | ID: Q1_Q2_Final.pdf-p1#chunk-2].",
            retrieved,
        )
        self.assertEqual(valid, retrieved)
        self.assertEqual(invalid, [])

        # Ordinary "Order ID: 12345" prose must NOT be flagged as an unverified citation
        valid2, invalid2 = retrieval.validate_citations(
            "Order ID: 12345 failed validation [Source: ACME.pdf, ID: ACME_Arch-p1#chunk-1].",
            retrieved,
        )
        self.assertEqual(valid2, ["ACME_Arch-p1#chunk-1"])
        self.assertEqual(invalid2, [])

        # Fabricated citation IDs are still caught
        valid3, invalid3 = retrieval.validate_citations(
            "Claim [Source: ACME.pdf, ID: ACME_Arch-p1#chunk-99].",
            retrieved,
        )
        self.assertEqual(valid3, [])
        self.assertEqual(invalid3, ["ACME_Arch-p1#chunk-99"])


if __name__ == "__main__":
    unittest.main()
