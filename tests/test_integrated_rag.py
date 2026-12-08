import unittest
from unittest.mock import Mock, patch

from run_integrated_rag import ANSWER_SCHEMA, OllamaJSONClient


class OllamaJSONClientTests(unittest.TestCase):
    @patch("run_integrated_rag.time.sleep")
    @patch("run_integrated_rag.requests.post")
    def test_increases_token_limit_after_truncated_json(self, post, _sleep):
        responses = []
        for raw in ('{"answer": "unfinished', '{"answer": "still unfinished'):
            response = Mock()
            response.json.return_value = {
                "response": raw,
                "done_reason": "length",
            }
            responses.append(response)

        valid_response = Mock()
        valid_response.json.return_value = {
            "response": '{"answer": "A concise answer"}',
            "done_reason": "stop",
        }
        responses.append(valid_response)
        request_options = []

        def capture_request(_url, *, json, timeout):
            request_options.append(dict(json["options"]))
            return responses.pop(0)

        post.side_effect = capture_request

        client = OllamaJSONClient(
            model="llama3:8b",
            url="http://localhost:11434/api/generate",
            num_ctx=4096,
        )

        result = client.generate(
            "Return JSON.",
            ANSWER_SCHEMA,
            num_predict=64,
        )

        self.assertEqual(result, {"answer": "A concise answer"})
        self.assertEqual(
            [options["num_predict"] for options in request_options],
            [64, 128, 256],
        )


if __name__ == "__main__":
    unittest.main()
