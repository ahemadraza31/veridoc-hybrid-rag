import os
import sys
import unittest
from collections.abc import Mapping
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ingest
import prompts
import llm_utils
import eval_suite


class _FakeUpload:
    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


class _AttrMapping(Mapping):
    """Minimal Mapping mimicking Streamlit's AttrDict (which is NOT a dict subclass)."""

    def __init__(self, data):
        self._data = data

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)


class TestIngestPromptsLLMAndEval(unittest.TestCase):
    def test_sample_document_and_chunk_id_sanitization(self):
        chunks = ingest.get_sample_document()
        self.assertGreaterEqual(len(chunks), 4)
        self.assertEqual(ingest.sanitize_chunk_id_part("Q1, Q2 [Final].pdf"), "Q1_Q2_Final_.pdf")

    def test_process_uploaded_files_handles_latin1_and_batch_dedupe(self):
        # Latin-1 encoded bytes (café) that fail strict UTF-8 decoding
        f1 = _FakeUpload("notes, [v1].txt", "Enterprise caf\xe9 policy for TLS 1.3.".encode("latin-1"))
        f2 = _FakeUpload("notes, [v1].txt", b"Duplicate within same batch")

        chunks, indexed, msgs = ingest.process_uploaded_files([f1, f2], existing_files=set())
        self.assertEqual(indexed, ["notes, [v1].txt"])
        self.assertEqual(len(chunks), 1)
        self.assertIn("café", chunks[0].page_content)
        self.assertNotIn(",", chunks[0].metadata["chunk_id"])
        self.assertNotIn("]", chunks[0].metadata["chunk_id"])
        self.assertTrue(any("Skipped" in m for m in msgs))

    def test_grounded_prompt_includes_injection_guardrail(self):
        p = prompts.build_grounded_prompt("ctx", "q")
        self.assertIn("untrusted", p.lower())
        self.assertIn("NOT_FOUND", p)

    def test_resolve_secret_key_supports_non_dict_mapping(self):
        secrets = _AttrMapping({"groq": _AttrMapping({"GROQ_API_KEY": "gsk_nested_123"})})
        self.assertEqual(llm_utils.resolve_secret_key("", secrets, ""), "gsk_nested_123")
        self.assertEqual(llm_utils.resolve_secret_key("gsk_env", secrets, ""), "gsk_env")

    def test_invoke_with_fallback_switches_on_429(self):
        calls = []

        class _Client:
            def __init__(self, model_name):
                self.model_name = model_name

            def invoke(self, _prompt):
                calls.append(self.model_name)
                if self.model_name == "qwen/qwen3.8-27b":
                    raise RuntimeError("Error code: 429 - rate_limit_exceeded on OTPM")
                return SimpleNamespace(content="<think>check</think>Grounded answer.")

        text, used_model, notice = llm_utils.invoke_with_fallback(
            "hello",
            preferred_model="qwen/qwen3.8-27b",
            temperature=0.1,
            api_key="test",
            client_factory=lambda m, _t, _mt, _k: _Client(m),
        )
        self.assertEqual(text, "Grounded answer.")
        self.assertEqual(used_model, "openai/gpt-oss-20b")
        self.assertIsNotNone(notice)
        self.assertEqual(calls, ["qwen/qwen3.8-27b", "openai/gpt-oss-20b"])

    def test_stream_with_fallback_switches_on_429_and_strips_think(self):
        class _Client:
            def __init__(self, model_name):
                self.model_name = model_name

            def stream(self, _msgs):
                if self.model_name == "openai/gpt-oss-20b":
                    raise RuntimeError("429 Too Many Requests: rate limit exceeded")
                yield SimpleNamespace(content="<thi")
                yield SimpleNamespace(content="nk>internal</think>Clean stream")

        it, used_model, notice = llm_utils.start_stream_with_fallback(
            [("human", "hi")],
            preferred_model="openai/gpt-oss-20b",
            temperature=0.1,
            api_key="test",
            client_factory=lambda m, _t, _mt, _k: _Client(m),
        )
        self.assertEqual("".join(it), "Clean stream")
        self.assertEqual(used_model, "openai/gpt-oss-120b")
        self.assertIsNotNone(notice)

    def test_sanitize_error_message_redacts_org_id(self):
        err = RuntimeError("Unexpected failure in org_01kvfsm9fvehz9h98z829dmq2y during call")
        cleaned = llm_utils.sanitize_error_message(err)
        self.assertNotIn("org_01kvfsm9fvehz9h98z829dmq2y", cleaned)
        self.assertIn("[redacted-org]", cleaned)

    def test_eval_json_extractor_and_separate_judge_guard(self):
        raw = 'Here is the score: {"faithfulness": 95, "correctness": 90, "rationale": "Solid."} Note {extra}.'
        parsed = eval_suite._extract_first_json_object(raw)
        self.assertEqual(parsed["faithfulness"], 95)
        self.assertEqual(parsed["correctness"], 90)
        self.assertNotEqual(
            eval_suite._resolve_separate_judge_model("openai/gpt-oss-120b", "openai/gpt-oss-120b"),
            "openai/gpt-oss-120b",
        )


if __name__ == "__main__":
    unittest.main()
