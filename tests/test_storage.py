import os
import sys
import time
import tempfile
import unittest
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import FakeEmbeddings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import storage


class TestStorageSessions(unittest.TestCase):
    def test_legacy_session_load_without_chunk_count_or_model(self):
        """Verify sessions saved before chunk_count and embedding_model existed still load cleanly."""
        sid = "deadbeefcafebabe"
        embed_model = FakeEmbeddings(size=8)
        chunks = [Document(page_content="Legacy document chunk", metadata={"chunk_id": "legacy#1"})]

        original_dir = storage.BASE_STORAGE_DIR
        with tempfile.TemporaryDirectory() as tmp_dir:
            storage.BASE_STORAGE_DIR = tmp_dir
            try:
                faiss_db = FAISS.from_documents(chunks, embed_model)
                storage.save_persisted_state(sid, faiss_db, chunks, ["legacy.pdf"], 0.5)

                # Overwrite metadata.json without chunk_count and embedding_model
                storage._atomic_write_json(
                    os.path.join(storage.get_session_dir(sid), "metadata.json"),
                    {"indexed_files": ["legacy.pdf"], "dense_weight": 0.5},
                )

                loaded_db, loaded_chunks, loaded_files, d_weight, _, warn = storage.load_persisted_state(
                    sid, embed_model, expected_embedding_model="all-MiniLM-L6-v2"
                )
                self.assertIsNotNone(loaded_db)
                self.assertEqual(len(loaded_chunks), 1)
                self.assertEqual(loaded_files, ["legacy.pdf"])
                self.assertEqual(d_weight, 0.5)
                self.assertIsNone(warn)
            finally:
                storage.BASE_STORAGE_DIR = original_dir

    def test_validate_session_id_blocks_traversal_and_invalid_ids(self):
        self.assertEqual(storage.validate_session_id("0123abcd"), "0123abcd")
        for bad in ("../etc", "short", "UPPERCASE1234", "abc_def_1234", ""):
            with self.assertRaises(ValueError):
                storage.validate_session_id(bad)

    def test_clear_index_state_preserves_chat_history(self):
        sid = "1122334455667788"
        embed_model = FakeEmbeddings(size=8)
        chunks = [Document(page_content="Sample chunk", metadata={"chunk_id": "s#1"})]
        history = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}]

        original_dir = storage.BASE_STORAGE_DIR
        with tempfile.TemporaryDirectory() as tmp_dir:
            storage.BASE_STORAGE_DIR = tmp_dir
            try:
                faiss_db = FAISS.from_documents(chunks, embed_model)
                storage.save_persisted_state(sid, faiss_db, chunks, ["sample.pdf"], 0.5)
                storage.save_chat_history(sid, history)

                storage.clear_index_state(sid)

                loaded_db, loaded_chunks, loaded_files, _, loaded_chat, warn = storage.load_persisted_state(
                    sid, embed_model
                )
                self.assertIsNone(loaded_db)
                self.assertEqual(loaded_chunks, [])
                self.assertEqual(loaded_files, [])
                self.assertEqual(loaded_chat, history)
                self.assertIsNone(warn)
            finally:
                storage.BASE_STORAGE_DIR = original_dir

    def test_malformed_chat_history_shape_recovers_cleanly(self):
        sid = "aabbccdd11223344"
        embed_model = FakeEmbeddings(size=8)

        original_dir = storage.BASE_STORAGE_DIR
        with tempfile.TemporaryDirectory() as tmp_dir:
            storage.BASE_STORAGE_DIR = tmp_dir
            try:
                s_dir = storage.get_session_dir(sid)
                storage._atomic_write_json(os.path.join(s_dir, "chat_history.json"), {"not": "a list"})
                _, _, _, _, loaded_chat, warn = storage.load_persisted_state(sid, embed_model)
                self.assertEqual(loaded_chat, [])
                self.assertIsNotNone(warn)
            finally:
                storage.BASE_STORAGE_DIR = original_dir

    def test_purge_old_sessions_only_removes_expired(self):
        old_sid = "0000000011111111"
        new_sid = "2222222233333333"

        original_dir = storage.BASE_STORAGE_DIR
        with tempfile.TemporaryDirectory() as tmp_dir:
            storage.BASE_STORAGE_DIR = tmp_dir
            try:
                storage.save_chat_history(old_sid, [{"role": "user", "content": "old"}])
                storage.save_chat_history(new_sid, [{"role": "user", "content": "new"}])

                old_dir = storage.get_session_dir(old_sid)
                old_file = os.path.join(old_dir, "chat_history.json")
                expired_ts = time.time() - (10 * 86400)
                os.utime(old_file, (expired_ts, expired_ts))
                os.utime(old_dir, (expired_ts, expired_ts))

                removed = storage.purge_old_sessions(max_age_days=7)
                self.assertEqual(removed, 1)
                self.assertFalse(os.path.exists(old_dir))
                self.assertTrue(os.path.exists(storage.get_session_dir(new_sid)))
            finally:
                storage.BASE_STORAGE_DIR = original_dir


if __name__ == "__main__":
    unittest.main()
