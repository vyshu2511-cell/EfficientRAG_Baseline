"""Tests for local HHEM faithfulness scoring."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from faithfulness_hhem import (
    HHEMFaithfulnessEvaluator,
    evaluate_results_file,
    extract_claims,
)


class FakeHHEM:
    def __init__(self, scores):
        self.scores = list(scores)
        self.pairs = []

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self

    def predict(self, pairs):
        self.pairs.extend(pairs)
        return [self.scores.pop(0) for _ in pairs]


class OOMOnceHHEM(FakeHHEM):
    def predict(self, pairs):
        if self.device.type == "mps":
            raise RuntimeError("Insufficient Memory on MPS")
        return super().predict(pairs)


class HHEMFaithfulnessTests(unittest.TestCase):
    def test_extracts_sentence_level_claims(self):
        self.assertEqual(
            extract_claims(
                "Einstein was born in Ulm. He won the Nobel Prize in 1921."
            ),
            [
                "Einstein was born in Ulm.",
                "He won the Nobel Prize in 1921.",
            ],
        )
        self.assertEqual(extract_claims("  "), [])

    def test_scores_supported_contradicted_and_unsupported_claims(self):
        model = FakeHHEM([0.96, 0.08, 0.24])
        evaluator = HHEMFaithfulnessEvaluator(
            model=model,
            device="cpu",
            batch_size=2,
        )

        result = evaluator.evaluate(
            "Einstein was born in Ulm. Einstein was born in 1900. "
            "Einstein won a Nobel Prize in 1960.",
            [{"chunk_index": 3, "title": "Biography", "text": "Einstein was born in Ulm in 1879."}],
        )

        scores = [claim["score"] for claim in result["claims"]]
        self.assertEqual(scores, [0.96, 0.08, 0.24])
        self.assertTrue(all(0.0 <= score <= 1.0 for score in scores))
        self.assertAlmostEqual(result["overall_score"], sum(scores) / len(scores))
        self.assertEqual(result["status"], "scored")
        self.assertEqual(len(model.pairs), 3)
        self.assertEqual(len(model.pairs[0][0]), len(model.pairs[1][0]))

    def test_multihop_claim_uses_combined_context_from_all_documents(self):
        model = FakeHHEM([0.89])
        evaluator = HHEMFaithfulnessEvaluator(model=model, device="cpu")
        evidence = [
            {
                "chunk_index": 11,
                "title": "Biography",
                "text": "Albert Einstein was born in Ulm.",
            },
            {
                "chunk_index": 29,
                "title": "Geography",
                "text": "Ulm is a city in Germany.",
            },
        ]

        result = evaluator.evaluate(
            "Albert Einstein was born in Germany.",
            evidence,
        )

        premise, hypothesis = model.pairs[0]
        self.assertIn("Albert Einstein was born in Ulm.", premise)
        self.assertIn("Ulm is a city in Germany.", premise)
        self.assertEqual(hypothesis, "Albert Einstein was born in Germany.")
        self.assertEqual(
            [ref["chunk_index"] for ref in result["claims"][0]["evidence_refs"]],
            [11, 29],
        )
        self.assertEqual(result["overall_score"], 0.89)

    def test_empty_context_scores_claims_zero_without_model_call(self):
        model = FakeHHEM([])
        evaluator = HHEMFaithfulnessEvaluator(model=model, device="cpu")

        result = evaluator.evaluate("Mars has two moons.", [])

        self.assertEqual(result["status"], "no_retrieved_context")
        self.assertEqual(result["overall_score"], 0.0)
        self.assertEqual(result["claims"][0]["score"], 0.0)
        self.assertEqual(model.pairs, [])

    def test_empty_answer_has_no_score(self):
        model = FakeHHEM([])
        evaluator = HHEMFaithfulnessEvaluator(model=model, device="cpu")

        result = evaluator.evaluate("", [{"text": "Some context."}])

        self.assertEqual(result["status"], "empty_answer")
        self.assertIsNone(result["overall_score"])
        self.assertEqual(result["claims"], [])
        self.assertEqual(model.pairs, [])

    def test_threshold_is_optional_and_keeps_raw_score(self):
        evaluator = HHEMFaithfulnessEvaluator(
            model=FakeHHEM([0.65]),
            device="cpu",
        )

        result = evaluator.evaluate(
            "The claim is factual.",
            [{"text": "Context."}],
            threshold=0.8,
        )

        self.assertEqual(result["claims"][0]["score"], 0.65)
        self.assertEqual(
            result["claims"][0]["threshold_result"],
            "below_threshold",
        )

    def test_mps_oom_retries_batch_on_cpu(self):
        import torch

        model = OOMOnceHHEM([0.72])
        evaluator = HHEMFaithfulnessEvaluator(
            model=model,
            device="mps",
            batch_size=8,
        )
        self.assertEqual(evaluator.batch_size, 1)

        with patch.object(torch.mps, "empty_cache"):
            result = evaluator.evaluate(
                "A factual claim.",
                [{"text": "Retrieved evidence."}],
            )

        self.assertEqual(evaluator.device.type, "cpu")
        self.assertEqual(evaluator.batch_size, 8)
        self.assertEqual(result["claims"][0]["score"], 0.72)

    def test_output_is_separate_and_preserves_input_metrics(self):
        evaluator = HHEMFaithfulnessEvaluator(
            model=FakeHHEM([0.91]),
            device="cpu",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "saved.json"
            source_data = {
                "model": "llama3:8b",
                "average_answer_f1": 0.5,
                "results": [
                    {
                        "question_number": 1,
                        "generated_answer": "Supported statement.",
                        "retrieved_chunks": [
                            {"chunk_index": 0, "title": "Doc"}
                        ],
                    }
                ],
            }
            source.write_text(json.dumps(source_data), encoding="utf-8")
            chunks_path = root / "chunks.jsonl"
            chunks_path.write_text(
                json.dumps({"text": "Supported statement."}) + "\n",
                encoding="utf-8",
            )
            output_path = evaluate_results_file(
                source,
                root / "faithfulness_hhem",
                chunks_path,
                evaluator=evaluator,
            )

            output = json.loads(output_path.read_text(encoding="utf-8"))
            original = json.loads(source.read_text(encoding="utf-8"))

        self.assertEqual(output_path.name, "saved_hhem.json")
        self.assertEqual(output["average_answer_f1"], 0.5)
        self.assertEqual(
            output["results"][0]["faithfulness_hhem"]["overall_score"],
            0.91,
        )
        self.assertNotIn("faithfulness_hhem", original["results"][0])

    def test_model_loading_failure_is_explained(self):
        with patch(
            "transformers.AutoModelForSequenceClassification.from_pretrained",
            side_effect=OSError("model not available"),
        ):
            with self.assertRaisesRegex(RuntimeError, "Unable to load HHEM model"):
                HHEMFaithfulnessEvaluator(device="cpu")


if __name__ == "__main__":
    unittest.main()
