import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch


# Keep these unit tests independent of downloading Hugging Face models. The
# production runner still imports the real transformers and reranker packages.
transformers_stub = types.ModuleType("transformers")
transformers_stub.AutoModel = object
transformers_stub.AutoTokenizer = object
sys.modules.setdefault("transformers", transformers_stub)

reranker_stub = types.ModuleType("reranker")


class _UnusedReranker:
    def __init__(self, *args, **kwargs):
        raise AssertionError("The model-backed reranker is not used in unit tests")


reranker_stub.CrossEncoderReranker = _UnusedReranker
sys.modules.setdefault("reranker", reranker_stub)

runner = importlib.import_module("run_integrated_rag")


class _FakeOllama:
    def __init__(self, response):
        self.response = response
        self.last_prompt = None

    def generate(self, prompt, schema, num_predict):
        self.last_prompt = prompt
        self.asserted_schema = schema
        self.asserted_num_predict = num_predict
        return self.response


class IntegratedCoreTests(unittest.TestCase):
    def test_ollama_retries_malformed_json_with_a_larger_output_limit(self):
        truncated = Mock()
        truncated.json.return_value = {
            "response": '{"answer": "Goog',
            "done_reason": "length",
        }
        complete = Mock()
        complete.json.return_value = {
            "response": '{"answer": "Google"}',
            "done_reason": "stop",
        }
        ollama = runner.OllamaJSONClient(
            model="llama3:8b",
            url="http://localhost:11434/api/generate",
            num_ctx=4096,
        )

        with patch(
            "run_integrated_rag.requests.post", side_effect=[truncated, complete]
        ) as post, patch("run_integrated_rag.time.sleep"):
            result = ollama.generate("question", runner.ANSWER_SCHEMA, 64)

        self.assertEqual(result, {"answer": "Google"})
        self.assertEqual(
            [call.kwargs["json"]["options"]["num_predict"] for call in post.call_args_list],
            [64, 128],
        )

    def test_ollama_error_includes_bounded_response_diagnostics(self):
        malformed = Mock()
        malformed.json.return_value = {
            "response": '{"answer": "unfinished',
            "done_reason": "length",
        }
        ollama = runner.OllamaJSONClient(
            model="llama3:8b",
            url="http://localhost:11434/api/generate",
            num_ctx=4096,
            retries=1,
        )

        with patch("run_integrated_rag.requests.post", return_value=malformed):
            with self.assertRaisesRegex(RuntimeError, "done_reason='length'") as error:
                ollama.generate("question", runner.ANSWER_SCHEMA, 64)

        self.assertIn('response preview=\'{"answer": "unfinished\'', str(error.exception))

    def test_merge_deduplicates_by_chunk_index_and_retains_hop_provenance(self):
        hop1 = [
            {"chunk_index": 1, "title": "A", "text": "a", "score": 0.8, "query": "q1"},
            {"chunk_index": 2, "title": "B", "text": "b", "score": 0.7, "query": "q1"},
        ]
        hop2 = [
            {"chunk_index": 2, "title": "B", "text": "b", "score": 0.9, "query": "q2"},
            {"chunk_index": 3, "title": "C", "text": "c", "score": 0.6, "query": "q2"},
        ]

        merged = runner.merge_and_deduplicate(hop1, hop2)
        by_index = {item["chunk_index"]: item for item in merged}

        self.assertEqual(set(by_index), {1, 2, 3})
        self.assertEqual(by_index[2]["retrieval_hops"], [1, 2])
        self.assertEqual(by_index[2]["hop_scores"], {"1": 0.7, "2": 0.9})
        self.assertEqual(by_index[2]["retrieval_queries"], ["q1", "q2"])
        self.assertAlmostEqual(by_index[2]["score"], 0.9)

    def test_reformulation_fallback_prevents_identical_followup_query(self):
        question = "Which company acquired the organization?"
        fake_ollama = _FakeOllama({"reformulated_query": question})
        first_hop = [{"title": "Article", "text": "The company was discussed."}]

        reformulated = runner.reformulate_query(
            question, first_hop, fake_ollama, num_predict=128
        )

        self.assertNotEqual(
            runner.normalize_answer(reformulated),
            runner.normalize_answer(question),
        )
        self.assertIn("FIRST-HOP RETRIEVED EVIDENCE", fake_ollama.last_prompt)
        self.assertEqual(fake_ollama.asserted_num_predict, 128)


    def test_pipeline_runs_end_to_end_with_mocked_models(self):
        class FakeTokenizer:
            def __call__(self, texts, **kwargs):
                batch_size = len(texts)
                return {
                    "input_ids": torch.ones((batch_size, 1), dtype=torch.long),
                    "attention_mask": torch.ones((batch_size, 1), dtype=torch.long),
                }

        class FakeModel:
            def to(self, device):
                return self

            def eval(self):
                return self

            def __call__(self, **encoded):
                batch_size = encoded["input_ids"].shape[0]
                hidden = torch.ones((batch_size, 1, 768), dtype=torch.float32)
                return types.SimpleNamespace(last_hidden_state=hidden)

        class FakeCrossEncoder:
            def __init__(self, *args, **kwargs):
                pass

            def rerank(self, query, candidates):
                ranked = []
                for rank, candidate in enumerate(candidates):
                    ranked.append({**candidate, "reranker_score": float(len(candidates) - rank)})
                return ranked

        class FakeOllamaClient:
            def __init__(self, *args, **kwargs):
                pass

            def generate(self, prompt, schema, num_predict):
                if "reformulated_query" in schema["properties"]:
                    return {"reformulated_query": "Ada Lovelace biography and contributions"}
                return {"answer": "Ada Lovelace"}

        original_tokenizer = runner.AutoTokenizer
        original_model = runner.AutoModel
        original_reranker = runner.CrossEncoderReranker
        original_ollama = runner.OllamaJSONClient
        try:
            runner.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda name: FakeTokenizer())
            runner.AutoModel = types.SimpleNamespace(from_pretrained=lambda name: FakeModel())
            runner.CrossEncoderReranker = FakeCrossEncoder
            runner.OllamaJSONClient = FakeOllamaClient

            with tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                questions_path = root / "questions.jsonl"
                chunks_path = root / "chunks.jsonl"
                embeddings_path = root / "embeddings.npy"
                output_path = root / "integrated_results.json"

                question = {
                    "question_id": "q_0000",
                    "query": "Who was Ada Lovelace?",
                    "answer": "Ada Lovelace",
                    "question_type": "inference_query",
                    "evidence_list": [{"title": "Ada biography", "url": "https://example.org/a"}],
                }
                chunks = [
                    {"chunk_id": "a1", "document_id": "a", "title": "Ada biography", "url": "https://example.org/a", "text": "Ada Lovelace was a mathematician."},
                    {"chunk_id": "b1", "document_id": "b", "title": "Other article", "url": "https://example.org/b", "text": "An unrelated article."},
                ]
                questions_path.write_text(json.dumps(question) + "\n", encoding="utf-8")
                chunks_path.write_text("\n".join(json.dumps(item) for item in chunks) + "\n", encoding="utf-8")
                np.save(embeddings_path, np.ones((2, 768), dtype=np.float32))

                args = runner.build_parser().parse_args([
                    "--num-questions", "1",
                    "--hop1-k", "1",
                    "--hop2-k", "1",
                    "--final-k", "1",
                    "--questions", str(questions_path),
                    "--chunks", str(chunks_path),
                    "--embeddings", str(embeddings_path),
                    "--output", str(output_path),
                    "--skip-hhem",
                ])
                written = runner.run(args)
                payload = json.loads(written.read_text(encoding="utf-8"))
                self.assertEqual(len(payload["results"]), 1)
                result = payload["results"][0]
                self.assertEqual(result["generated_answer"], "Ada Lovelace")
                self.assertEqual(result["reformulated_query"], "Ada Lovelace biography and contributions")
                self.assertEqual(result["hop1_candidate_count"], 1)
                self.assertEqual(result["hop2_candidate_count"], 1)
                self.assertEqual(len(result["retrieved_chunks"]), 1)
                self.assertTrue(output_path.with_name("integrated_results_metrics.json").is_file())
        finally:
            runner.AutoTokenizer = original_tokenizer
            runner.AutoModel = original_model
            runner.CrossEncoderReranker = original_reranker
            runner.OllamaJSONClient = original_ollama

    def test_compact_chunk_preserves_scores_and_rank(self):
        compact = runner.compact_chunk(
            {
                "chunk_index": 7,
                "title": "Evidence",
                "score": 0.4,
                "reranker_score": 6.2,
                "retrieval_hops": [1, 2],
                "hop_scores": {"1": 0.4, "2": 0.5},
                "retrieval_queries": ["original", "follow-up"],
                "text": "full text should be restored from chunks.jsonl",
            },
            rerank_rank=1,
        )
        self.assertEqual(compact["chunk_index"], 7)
        self.assertEqual(compact["rerank_rank"], 1)
        self.assertAlmostEqual(compact["reranker_score"], 6.2)
        self.assertNotIn("text", compact)


if __name__ == "__main__":
    unittest.main()
