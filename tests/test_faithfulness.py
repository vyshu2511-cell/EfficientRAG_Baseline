"""Tests for model-judged faithfulness scoring."""

import json
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from faithfulness import check_faithfulness, evaluate_results_file


class FaithfulnessTests(unittest.TestCase):
    @patch("faithfulness.requests.post")
    def test_scores_supported_claims_and_uses_selected_model(self, post):
        post.return_value = Mock(
            json=lambda: {
                "response": json.dumps(
                    {
                        "claims": [
                            {
                                "claim": "A supported claim",
                                "supported": True,
                                "evidence": "Direct evidence",
                            },
                            {
                                "claim": "An unsupported claim",
                                "supported": False,
                                "evidence": "",
                            },
                        ]
                    }
                )
            }
        )
        post.return_value.raise_for_status.return_value = None

        result = check_faithfulness(
            "An answer",
            [{"title": "Source", "text": "Source text"}],
            "llama3.2:latest",
        )

        self.assertEqual(result["faithfulness_score"], 0.5)
        self.assertEqual(len(result["faithfulness_claims"]), 2)
        self.assertEqual(post.call_args.kwargs["json"]["model"], "llama3.2:latest")

    @patch("faithfulness.requests.post")
    def test_no_factual_claims_have_no_score(self, post):
        post.return_value = Mock(
            json=lambda: {"response": json.dumps({"claims": []})}
        )
        post.return_value.raise_for_status.return_value = None

        result = check_faithfulness(
            "Insufficient information.", [], "llama3.2:latest"
        )

        self.assertIsNone(result["faithfulness_score"])

    @patch("faithfulness.requests.post")
    def test_rejects_malformed_judge_output(self, post):
        post.return_value = Mock(json=lambda: {"response": '{"claims":"bad"}'})
        post.return_value.raise_for_status.return_value = None

        post.side_effect = [
            Mock(
                json=lambda: {"response": '{"claims":"bad"}'},
                raise_for_status=Mock(return_value=None),
            )
            for _ in range(3)
        ]
        with self.assertRaisesRegex(ValueError, "claims list"):
            check_faithfulness("Answer", [], "llama3.2:latest")

    @patch("faithfulness.requests.post")
    def test_retries_truncated_json_with_a_larger_output_limit(self, post):
        truncated = Mock(
            json=lambda: {
                "response": '{"claims":[{"claim":"fact","supported":',
                "done_reason": "length",
            },
            raise_for_status=Mock(return_value=None),
        )
        valid = Mock(
            json=lambda: {
                "response": json.dumps(
                    {
                        "claims": [
                            {
                                "claim": "A fact",
                                "supported": True,
                                "evidence": "Direct evidence",
                            }
                        ]
                    }
                )
            },
            raise_for_status=Mock(return_value=None),
        )
        requests = []

        def capture_request(*args, **kwargs):
            requests.append(copy.deepcopy(kwargs["json"]))
            return [truncated, valid][len(requests) - 1]

        post.side_effect = capture_request

        result = check_faithfulness("An answer", [], "llama3.2:latest")

        self.assertEqual(result["faithfulness_score"], 1.0)
        self.assertEqual(requests[0]["options"]["num_predict"], 512)
        self.assertEqual(requests[1]["options"]["num_predict"], 1024)

    @patch("faithfulness.check_faithfulness")
    def test_cli_pipeline_writes_enriched_copy_and_resolves_chunk_text(self, judge):
        judge.return_value = {
            "faithfulness_score": 1.0,
            "faithfulness_claims": [
                {
                    "claim": "A supported claim",
                    "supported": True,
                    "evidence": "Source text",
                }
            ],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_path = root / "existing_results.json"
            chunks_path = root / "chunks.jsonl"
            output_dir = root / "faithfulness_check"
            input_data = {
                "model": "llama3.2:latest",
                "results": [
                    {
                        "question_number": 1,
                        "generated_answer": "An answer",
                        "retrieved_chunks": [
                            {"chunk_index": 0, "title": "Source"}
                        ],
                    }
                ],
            }
            input_path.write_text(json.dumps(input_data), encoding="utf-8")
            chunks_path.write_text(
                json.dumps({"title": "Source", "text": "Source text"}) + "\n",
                encoding="utf-8",
            )

            output_path = evaluate_results_file(
                input_path,
                output_dir,
                chunks_path,
                workers=1,
            )

            output_data = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(
                output_path,
                output_dir / "existing_results_faithfulness.json",
            )
            self.assertEqual(output_data["average_faithfulness"], 1.0)
            self.assertNotIn(
                "faithfulness_score",
                json.loads(input_path.read_text(encoding="utf-8"))["results"][0],
            )
            self.assertEqual(
                judge.call_args.args[1][0]["text"],
                "Source text",
            )


if __name__ == "__main__":
    unittest.main()
