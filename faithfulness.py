"""Model-judged faithfulness scoring for generated RAG answers."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import requests


def check_faithfulness(
    answer: str,
    retrieved_chunks: Sequence[Dict[str, Any]],
    model_name: str,
    num_context: int = 4096,
    num_predict: int = 512,
) -> Dict[str, Any]:
    """Score the fraction of answer claims supported by retrieved context."""
    context = "\n\n".join(
        f"[Document {index}]\n"
        f"Title: {chunk.get('title', '')}\n"
        f"Content: {chunk.get('text', '')}"
        for index, chunk in enumerate(retrieved_chunks, 1)
    )
    prompt = f"""Evaluate whether each factual claim in the answer is supported
by the retrieved documents. Split compound statements into separate claims.
Only use information in the documents; do not use outside knowledge or the
reference answer. A claim is supported only when the documents provide direct
evidence for it. For supported claims, include a short supporting quote or
faithful paraphrase from the documents. For unsupported claims, use an empty
evidence string. Do not invent claims that are not in the answer.

If the answer contains no factual claims (for example, an explicit abstention),
return an empty claims list.

RETRIEVED DOCUMENTS:
{context}

ANSWER:
{answer}
"""
    response_schema = {
        "type": "object",
        "properties": {
            "claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "claim": {"type": "string"},
                        "supported": {"type": "boolean"},
                        "evidence": {"type": "string"},
                    },
                    "required": ["claim", "supported", "evidence"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["claims"],
        "additionalProperties": False,
    }
    request = {
        "model": model_name,
        "prompt": prompt,
        "format": response_schema,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_ctx": num_context,
            "num_predict": num_predict,
        },
    }

    validated_claims: List[Dict[str, Any]] | None = None
    last_error: ValueError | None = None
    last_stop_reason = None
    for attempt in range(3):
        response = requests.post(
            "http://localhost:11434/api/generate",
            json=request,
            timeout=600,
        )
        response.raise_for_status()
        response_data = response.json()
        last_stop_reason = (
            response_data.get("done_reason")
            if isinstance(response_data, dict)
            else None
        )
        try:
            if not isinstance(response_data, dict):
                raise ValueError("Ollama response must be a JSON object.")
            raw_result = response_data.get("response")
            if not isinstance(raw_result, str):
                raise ValueError("Ollama response is missing its response text.")
            result = json.loads(raw_result)
            claims = result.get("claims") if isinstance(result, dict) else None
            if not isinstance(claims, list):
                raise ValueError(
                    "Faithfulness judge response must contain a claims list."
                )

            validated_claims = []
            for claim in claims:
                if (
                    not isinstance(claim, dict)
                    or not isinstance(claim.get("claim"), str)
                    or not claim["claim"].strip()
                    or not isinstance(claim.get("supported"), bool)
                    or not isinstance(claim.get("evidence"), str)
                ):
                    raise ValueError(
                        "Faithfulness judge returned a malformed claim."
                    )
                validated_claims.append(
                    {
                        "claim": claim["claim"].strip(),
                        "supported": claim["supported"],
                        "evidence": claim["evidence"].strip(),
                    }
                )
            break
        except (json.JSONDecodeError, ValueError) as error:
            last_error = ValueError(str(error))
            if attempt == 2:
                raise ValueError(
                    "Faithfulness judge returned invalid or truncated output "
                    f"after {attempt + 1} attempts (done_reason="
                    f"{last_stop_reason!r}): {error}"
                ) from error
            request["options"]["num_predict"] *= 2

    if validated_claims is None:
        raise ValueError("Faithfulness judge did not return valid claims.") from last_error

    score = (
        sum(claim["supported"] for claim in validated_claims)
        / len(validated_claims)
        if validated_claims
        else None
    )
    return {
        "faithfulness_score": score,
        "faithfulness_claims": validated_claims,
    }


def load_chunks(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def get_retrieved_chunks(
    result: Dict[str, Any],
    chunks: Sequence[Dict[str, Any]] | None,
) -> List[Dict[str, Any]]:
    saved_chunks = result.get("retrieved_chunks")
    if not isinstance(saved_chunks, list):
        raise ValueError(
            f"Question {result.get('question_number', '?')} has no "
            "retrieved_chunks list."
        )

    retrieved: List[Dict[str, Any]] = []
    for saved_chunk in saved_chunks:
        if not isinstance(saved_chunk, dict):
            raise ValueError("A retrieved_chunks entry is not an object.")
        if isinstance(saved_chunk.get("text"), str) and saved_chunk["text"]:
            retrieved.append(saved_chunk)
            continue

        chunk_index = saved_chunk.get("chunk_index")
        if (
            chunks is None
            or type(chunk_index) is not int
            or not 0 <= chunk_index < len(chunks)
        ):
            raise ValueError(
                f"Cannot load source text for question "
                f"{result.get('question_number', '?')}: invalid or missing "
                f"chunk_index ({chunk_index!r}). Supply the matching "
                "processed/chunks.jsonl with --chunks."
            )
        retrieved.append({**chunks[chunk_index], **saved_chunk})
    return retrieved


def evaluate_results_file(
    results_path: Path,
    output_dir: Path,
    chunks_path: Path,
    model_name: str | None = None,
    workers: int = 2,
    num_context: int = 4096,
    num_predict: int = 128,
) -> Path:
    """Score saved answers and write an enriched copy to output_dir."""
    data = json.loads(results_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError("Input JSON must contain a results list.")

    results = data["results"]
    if any(not isinstance(result, dict) for result in results):
        raise ValueError("Every entry in results must be a JSON object.")
    for result in results:
        if not isinstance(result.get("generated_answer"), str):
            raise ValueError(
                f"Question {result.get('question_number', '?')} has no "
                "generated_answer string."
            )
        if not isinstance(result.get("retrieved_chunks"), list):
            raise ValueError(
                f"Question {result.get('question_number', '?')} has no "
                "retrieved_chunks list."
            )

    selected_model = model_name or data.get("model")
    if not isinstance(selected_model, str) or not selected_model.strip():
        raise ValueError(
            "No model found in the results file. Specify one with --model."
        )
    if workers < 1 or num_context < 1 or num_predict < 1:
        raise ValueError("workers, num_context, and num_predict must be positive.")

    needs_source_chunks = any(
        not (isinstance(chunk, dict) and isinstance(chunk.get("text"), str)
             and chunk["text"])
        for result in results
        for chunk in result.get("retrieved_chunks", [])
    )
    chunks = None
    if needs_source_chunks:
        if not chunks_path.is_file():
            raise FileNotFoundError(
                f"Chunk source file not found: {chunks_path}. "
                "Pass its location with --chunks."
            )
        chunks = load_chunks(chunks_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{results_path.stem}_faithfulness.json"
    retrieved_contexts = [
        get_retrieved_chunks(result, chunks)
        for result in results
    ]
    for result in results:
        result.pop("faithfulness_score", None)
        result.pop("faithfulness_claims", None)
    data["faithfulness_check_enabled"] = True
    data["faithfulness_model"] = selected_model
    data["faithfulness_questions_scored"] = 0
    data["average_faithfulness"] = None

    def save_results() -> None:
        scores = [
            result["faithfulness_score"]
            for result in results
            if isinstance(result.get("faithfulness_score"), (int, float))
        ]
        data["faithfulness_questions_scored"] = len(scores)
        data["average_faithfulness"] = (
            sum(scores) / len(scores) if scores else None
        )
        output_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def score_result(
        entry: tuple[Dict[str, Any], List[Dict[str, Any]]],
    ) -> Dict[str, Any]:
        result, retrieved = entry
        return check_faithfulness(
            result["generated_answer"],
            retrieved,
            selected_model,
            num_context,
            num_predict,
        )

    save_results()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        evaluations = executor.map(score_result, zip(results, retrieved_contexts))
        for result, evaluation in zip(results, evaluations):
            result.update(evaluation)
            save_results()
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score faithfulness in saved RAG answer results."
    )
    parser.add_argument(
        "results",
        type=Path,
        help="Existing RAG results JSON file",
    )
    parser.add_argument(
        "--model",
        help="Ollama judge model (defaults to the model recorded in the results)",
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path(__file__).resolve().parent / "processed" / "chunks.jsonl",
        help="Source chunks JSONL used to recover retrieved text",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "faithfulness_check",
        help="Folder for the enriched result JSON",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--num-context", type=int, default=4096)
    parser.add_argument("--num-predict", type=int, default=512)
    args = parser.parse_args()

    output_path = evaluate_results_file(
        args.results,
        args.output_dir,
        args.chunks,
        args.model,
        args.workers,
        args.num_context,
        args.num_predict,
    )
    print(f"Faithfulness results saved to: {output_path}")


if __name__ == "__main__":
    main()
