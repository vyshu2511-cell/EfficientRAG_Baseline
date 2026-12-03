"""Local HHEM faithfulness scoring for saved RAG results."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple


HHEM_MODEL_ID = "vectara/hallucination_evaluation_model"
SENTENCE_BOUNDARY = re.compile(r'(?<=[.!?])["\')\]]*\s+|[\r\n]+')
LIST_PREFIX = re.compile(r"^\s*(?:[-*]\s+|\d+[.)]\s+)")


def extract_claims(answer: str | None) -> List[str]:
    """Split an answer into sentence-level claims without an NLP model."""
    if answer is None:
        return []
    if not isinstance(answer, str):
        raise ValueError("Answer text must be a string or None.")
    if not answer.strip():
        return []

    claims = []
    for fragment in SENTENCE_BOUNDARY.split(answer.strip()):
        claim = LIST_PREFIX.sub("", fragment).strip()
        if claim:
            claims.append(claim)
    return claims


def load_chunks(path: Path) -> List[Dict[str, Any]]:
    chunks = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        chunk = json.loads(line)
        if not isinstance(chunk, dict):
            raise ValueError(f"Chunk record on line {line_number} is not an object.")
        chunks.append(chunk)
    return chunks


def restore_retrieved_chunks(
    result: Mapping[str, Any],
    source_chunks: Sequence[Mapping[str, Any]] | None,
) -> List[Dict[str, Any]]:
    """Resolve saved chunk indexes to full text while retaining saved metadata."""
    saved_chunks = result.get("retrieved_chunks", [])
    if saved_chunks is None:
        return []
    if not isinstance(saved_chunks, list):
        raise ValueError(
            f"Question {result.get('question_number', '?')} has an invalid "
            "retrieved_chunks value; expected a list."
        )

    retrieved = []
    for saved in saved_chunks:
        if not isinstance(saved, dict):
            raise ValueError("A retrieved_chunks entry is not a JSON object.")
        if isinstance(saved.get("text"), str) and saved["text"].strip():
            retrieved.append(dict(saved))
            continue

        chunk_index = saved.get("chunk_index")
        if (
            source_chunks is None
            or type(chunk_index) is not int
            or not 0 <= chunk_index < len(source_chunks)
        ):
            raise ValueError(
                f"Cannot resolve retrieved text for question "
                f"{result.get('question_number', '?')}: invalid or missing "
                f"chunk_index ({chunk_index!r}). Provide the matching chunk "
                "JSONL file with --chunks."
            )
        retrieved.append({**source_chunks[chunk_index], **saved})
    return retrieved


class HHEMFaithfulnessEvaluator:
    """Reuse one local HHEM model to score claim/evidence pairs in batches."""

    def __init__(
        self,
        model_id: str = HHEM_MODEL_ID,
        batch_size: int = 4,
        device: str | None = None,
        model: Any = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        try:
            import torch

            if device is None:
                if torch.cuda.is_available():
                    device = "cuda"
                elif (
                    hasattr(torch.backends, "mps")
                    and torch.backends.mps.is_available()
                ):
                    device = "mps"
                else:
                    device = "cpu"
            self.device = torch.device(device)

            if model is None:
                from transformers import AutoModelForSequenceClassification

                model = AutoModelForSequenceClassification.from_pretrained(
                    model_id,
                    trust_remote_code=True,
                )
            self.model = model.to(self.device)
            self.model.eval()
        except Exception as error:
            raise RuntimeError(
                f"Unable to load HHEM model {model_id!r} on {device or 'auto'}; "
                "check the Transformers/PyTorch installation and model access."
            ) from error

        self.model_id = model_id
        self.requested_batch_size = batch_size
        self.batch_size = 1 if self.device.type == "mps" else batch_size
        if self.device.type == "mps" and batch_size > 1:
            print("HHEM on MPS uses batch size 1 to reduce memory use.")

    @staticmethod
    def _context(
        retrieved_chunks: Sequence[Mapping[str, Any]] | None,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        passages = []
        references = []
        for index, chunk in enumerate(retrieved_chunks or [], 1):
            text = chunk.get("text")
            if not isinstance(text, str) or not text.strip():
                continue

            title = str(chunk.get("title") or f"Retrieved document {index}")
            chunk_index = chunk.get("chunk_index")
            passages.append(
                f"[Evidence {index}; chunk_index={chunk_index}; title={title}]\n"
                f"{text.strip()}"
            )
            reference = {
                key: chunk[key]
                for key in ("chunk_index", "title", "document_id", "url")
                if key in chunk
            }
            references.append(reference)
        return "\n\n".join(passages), references

    def _predict_pairs(self, pairs: Sequence[Tuple[str, str]]) -> List[float]:
        scores: List[float] = []
        start = 0
        while start < len(pairs):
            batch = pairs[start:start + self.batch_size]
            try:
                batch_scores = self._predict_batch(batch)
            except Exception as error:
                if self.device.type not in ("mps", "cuda") or not self._is_oom(error):
                    raise RuntimeError(
                        "HHEM inference failed; check the selected device and "
                        "available memory."
                    ) from error
                self._move_to_cpu()
                try:
                    batch_scores = self._predict_batch(batch)
                except Exception as cpu_error:
                    raise RuntimeError(
                        "HHEM inference failed after retrying the batch on CPU."
                    ) from cpu_error
            scores.extend(batch_scores)
            start += len(batch)
        return scores

    def _predict_batch(self, batch: Sequence[Tuple[str, str]]) -> List[float]:
        output = self.model.predict(batch)
        if hasattr(output, "detach"):
            output = output.detach().cpu().reshape(-1).tolist()
        elif hasattr(output, "tolist"):
            output = output.tolist()
        if not isinstance(output, (list, tuple)):
            output = [output]
        if len(output) != len(batch):
            raise ValueError(
                "HHEM returned a different number of scores than input pairs."
            )

        scores = [float(value) for value in output]
        for score in scores:
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError(
                    f"HHEM returned an invalid faithfulness score: {score!r}."
                )
        return scores

    @staticmethod
    def _is_oom(error: Exception) -> bool:
        message = str(error).lower()
        return any(
            phrase in message
            for phrase in ("out of memory", "insufficient memory", "oom")
        )

    def _move_to_cpu(self) -> None:
        import torch

        old_device = self.device
        try:
            self.model.to(torch.device("cpu"))
            if old_device.type == "mps" and hasattr(torch, "mps"):
                torch.mps.empty_cache()
            elif old_device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as error:
            raise RuntimeError(
                f"HHEM ran out of memory on {old_device} and could not move "
                "the model to CPU."
            ) from error

        self.device = torch.device("cpu")
        self.batch_size = self.requested_batch_size
        print(f"HHEM ran out of memory on {old_device}; retrying on CPU.")

    def evaluate_batch(
        self,
        samples: Sequence[
            Tuple[str | None, Sequence[Mapping[str, Any]] | None]
        ],
        threshold: float | None = None,
    ) -> List[Dict[str, Any]]:
        """Evaluate several answers, batching all claim/evidence pairs."""
        if threshold is not None and not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1.")

        evaluations = []
        pairs: List[Tuple[str, str]] = []
        pair_locations: List[Tuple[int, int]] = []

        for sample_index, (answer, retrieved_chunks) in enumerate(samples):
            claims = extract_claims(answer)
            context, evidence_refs = self._context(retrieved_chunks)
            status = (
                "empty_answer"
                if not claims
                else "scored"
                if context
                else "no_retrieved_context"
            )
            claim_results = []
            for claim_index, claim in enumerate(claims):
                claim_result: Dict[str, Any] = {
                    "claim": claim,
                    "score": 0.0 if not context else None,
                    "status": "no_retrieved_context" if not context else "scored",
                    "evidence_refs": evidence_refs,
                }
                if threshold is not None and not context:
                    claim_result["threshold_result"] = "not_assessed"
                claim_results.append(claim_result)
                if context:
                    pairs.append((context, claim))
                    pair_locations.append((sample_index, claim_index))

            evaluations.append(
                {
                    "status": status,
                    "threshold": threshold,
                    "overall_score": None,
                    "claims": claim_results,
                }
            )

        scores = self._predict_pairs(pairs)
        for (sample_index, claim_index), score in zip(pair_locations, scores):
            claim_result = evaluations[sample_index]["claims"][claim_index]
            claim_result["score"] = score
            if threshold is not None:
                claim_result["threshold_result"] = (
                    "meets_threshold" if score >= threshold else "below_threshold"
                )

        for evaluation in evaluations:
            claim_scores = [
                claim["score"] for claim in evaluation["claims"]
            ]
            if claim_scores:
                evaluation["overall_score"] = sum(claim_scores) / len(claim_scores)
        return evaluations

    def evaluate(
        self,
        answer: str | None,
        retrieved_chunks: Sequence[Mapping[str, Any]] | None,
        threshold: float | None = None,
    ) -> Dict[str, Any]:
        """Convenience method for scoring one answer."""
        return self.evaluate_batch([(answer, retrieved_chunks)], threshold)[0]


def evaluate_results_file(
    results_path: Path,
    output_dir: Path,
    chunks_path: Path,
    model_id: str = HHEM_MODEL_ID,
    batch_size: int = 4,
    device: str | None = None,
    threshold: float | None = None,
    evaluator: HHEMFaithfulnessEvaluator | None = None,
) -> Path:
    """Score saved RAG results and write an enriched copy."""
    data = json.loads(results_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError("Input JSON must contain a results list.")
    results = data["results"]
    if any(not isinstance(result, dict) for result in results):
        raise ValueError("Every entry in results must be a JSON object.")
    for result in results:
        retrieved = result.get("retrieved_chunks")
        if retrieved is not None and not isinstance(retrieved, list):
            raise ValueError(
                f"Question {result.get('question_number', '?')} has an invalid "
                "retrieved_chunks value; expected a list."
            )

    needs_source_chunks = any(
        not (
            isinstance(chunk, dict)
            and isinstance(chunk.get("text"), str)
            and chunk["text"].strip()
        )
        for result in results
        for chunk in (result.get("retrieved_chunks") or [])
    )
    source_chunks = None
    if needs_source_chunks:
        if not chunks_path.is_file():
            raise FileNotFoundError(
                f"Chunk source file not found: {chunks_path}. "
                "Pass its location with --chunks."
            )
        source_chunks = load_chunks(chunks_path)

    retrieved_contexts = [
        restore_retrieved_chunks(result, source_chunks)
        for result in results
    ]
    samples = [
        (result.get("generated_answer"), context)
        for result, context in zip(results, retrieved_contexts)
    ]
    if evaluator is None and results:
        evaluator = HHEMFaithfulnessEvaluator(
            model_id=model_id,
            batch_size=batch_size,
            device=device,
        )
    judgments = (
        evaluator.evaluate_batch(samples, threshold=threshold)
        if evaluator is not None
        else []
    )

    for result, judgment in zip(results, judgments):
        result["faithfulness_hhem"] = judgment

    scored = [
        judgment["overall_score"]
        for judgment in judgments
        if judgment["overall_score"] is not None
    ]
    data["faithfulness_hhem_summary"] = {
        "model_id": model_id,
        "device": str(evaluator.device) if evaluator is not None else None,
        "batch_size": evaluator.batch_size if evaluator is not None else batch_size,
        "threshold": threshold,
        "questions_scored": len(scored),
        "claims_evaluated": sum(len(item["claims"]) for item in judgments),
        "average_score": sum(scored) / len(scored) if scored else None,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{results_path.stem}_hhem.json"
    output_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate saved RAG answers with local Vectara HHEM."
    )
    parser.add_argument("results", type=Path, help="Saved RAG results JSON file")
    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path(__file__).resolve().parent / "processed" / "chunks.jsonl",
        help="Source chunks JSONL used to recover retrieved text",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "faithfulness_hhem",
        help="Folder where the enriched JSON will be written",
    )
    parser.add_argument("--model-id", default=HHEM_MODEL_ID)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", help="Override automatic cpu/cuda/mps selection")
    parser.add_argument(
        "--threshold",
        type=float,
        help="Optional decision threshold; raw HHEM scores are always retained",
    )
    args = parser.parse_args()

    try:
        output_path = evaluate_results_file(
            args.results,
            args.output_dir,
            args.chunks,
            model_id=args.model_id,
            batch_size=args.batch_size,
            device=args.device,
            threshold=args.threshold,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        parser.exit(2, f"faithfulness_hhem: error: {error}\n")
    print(f"HHEM faithfulness results saved to: {output_path}")


if __name__ == "__main__":
    main()
