import unittest

from eval_integrated import calculate_metrics, retrieval_metrics


class IntegratedEvaluationTests(unittest.TestCase):
    def test_retrieval_metrics_and_complete_evidence(self):
        metrics = retrieval_metrics(
            [
                {"title": "Unrelated"},
                {"title": "Article A"},
                {"title": "Article B"},
            ],
            ["Article A", "Article B"],
        )
        self.assertAlmostEqual(metrics["precision_at_k"], 2 / 3)
        self.assertAlmostEqual(metrics["recall_at_k"], 1.0)
        self.assertAlmostEqual(metrics["mrr"], 0.5)
        self.assertTrue(metrics["complete_evidence"])

    def test_question_type_breakdown_is_reported(self):
        questions = [
            {"question_id": "q1", "answer": "A", "question_type": "comparison_query", "evidence_list": []},
            {"question_id": "q2", "answer": "B", "question_type": "temporal_query", "evidence_list": []},
        ]
        results = [
            {"question_id": "q1", "question_number": 1, "question_type": "comparison_query", "generated_answer": "A", "reference_answer": "A", "retrieved_chunks": []},
            {"question_id": "q2", "question_number": 2, "question_type": "temporal_query", "generated_answer": "Insufficient information.", "reference_answer": "B", "retrieved_chunks": []},
        ]
        summary = calculate_metrics(results, questions)
        self.assertEqual(summary["by_question_type"]["comparison_query"]["questions"], 1)
        self.assertAlmostEqual(summary["by_question_type"]["comparison_query"]["exact_match"], 1.0)
        self.assertAlmostEqual(summary["by_question_type"]["temporal_query"]["null_abstention_rate"], 1.0)

    def test_unanswerable_questions_are_excluded_from_retrieval_means(self):
        questions = [
            {
                "question_id": "q1",
                "query": "Which person?",
                "answer": "Ada Lovelace",
                "evidence_list": [{"title": "Biography"}],
            },
            {
                "question_id": "q2",
                "query": "Unknown question?",
                "answer": "Insufficient information.",
                "evidence_list": [],
            },
        ]
        results = [
            {
                "question_id": "q1",
                "question_number": 1,
                "generated_answer": "Ada Lovelace",
                "reference_answer": "Ada Lovelace",
                "retrieved_chunks": [{"title": "Biography"}],
            },
            {
                "question_id": "q2",
                "question_number": 2,
                "generated_answer": "Insufficient information.",
                "reference_answer": "Insufficient information.",
                "retrieved_chunks": [{"title": "Unrelated"}],
            },
        ]
        summary = calculate_metrics(results, questions)
        self.assertEqual(summary["questions_evaluated"], 2)
        self.assertEqual(summary["answerable_questions"], 1)
        self.assertEqual(summary["unanswerable_questions"], 1)
        self.assertAlmostEqual(summary["exact_match"], 1.0)
        self.assertAlmostEqual(summary["precision_at_k_answerable_only"], 1.0)
        self.assertAlmostEqual(summary["recall_at_k_answerable_only"], 1.0)
        self.assertAlmostEqual(summary["complete_evidence_rate_answerable_only"], 1.0)
        self.assertAlmostEqual(summary["null_abstention_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
