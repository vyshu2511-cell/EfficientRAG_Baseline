#!/usr/bin/env python3
"""Evaluation utilities for integrated MultiHopRAG outputs."""
from __future__ import annotations

import argparse
import json
import re
import string
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence


def normalize_answer(text: Any) -> str:
    value = str(text or "").lower()
    value = "".join(char for char in value if char not in string.punctuation)
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    return " ".join(value.split())


def exact_match(prediction: str, reference: str) -> int:
    return int(normalize_answer(prediction) == normalize_answer(reference))


def answer_f1(prediction: str, reference: str) -> float:
    predicted = normalize_answer(prediction).split()
    expected = normalize_answer(reference).split()
    if not predicted or not expected:
        return float(predicted == expected)
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2.0 * precision * recall / (precision + recall)


def unique_gold_titles(question: Mapping[str, Any]) -> List[str]:
    seen = set()
    titles: List[str] = []
    for evidence in question.get("evidence_list", []) or []:
        title = str(evidence.get("title", "")).strip()
        if title and title not in seen:
            seen.add(title)
            titles.append(title)
    return titles


def retrieval_metrics(
    retrieved_chunks: Sequence[Mapping[str, Any]],
    gold_titles: Sequence[str],
) -> Dict[str, Any]:
    """Match by article title, preserving the project's metric convention.

    Precision counts relevant retrieved chunks / retrieved chunks. Recall and
    complete-evidence rate operate on unique supporting article titles. MRR is
    the reciprocal rank of the first retrieved chunk whose title is relevant.
    """
    if not gold_titles:
        return {
            "precision_at_k": None,
            "recall_at_k": None,
            "mrr": None,
            "complete_evidence": None,
            "retrieved_gold_titles": [],
        }
    gold = set(gold_titles)
    relevant_chunks = [
        chunk for chunk in retrieved_chunks
        if str(chunk.get("title", "")).strip() in gold
    ]
    precision = len(relevant_chunks) / len(retrieved_chunks) if retrieved_chunks else 0.0
    found_titles = {
        str(chunk.get("title", "")).strip()
        for chunk in retrieved_chunks
        if str(chunk.get("title", "")).strip() in gold
    }
    recall = len(found_titles) / len(gold)
    first_rank = next(
        (rank for rank, chunk in enumerate(retrieved_chunks, 1)
         if str(chunk.get("title", "")).strip() in gold),
        None,
    )
    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "mrr": 1.0 / first_rank if first_rank else 0.0,
        "complete_evidence": found_titles == gold,
        "retrieved_gold_titles": sorted(found_titles),
    }


def is_abstention(answer: str) -> bool:
    normalized = normalize_answer(answer)
    patterns = (
        "insufficient information",
        "insufficient evidence",
        "not enough information",
        "not enough evidence",
        "cannot determine",
        "cannot be determined",
        "unable to determine",
    )
    return any(pattern in normalized for pattern in patterns)


def calculate_metrics(
    results: Sequence[Mapping[str, Any]],
    questions: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    by_id = {
        str(question.get("question_id")): question
        for question in questions if question.get("question_id") is not None
    }
    by_number = {index + 1: question for index, question in enumerate(questions)}

    em_scores: List[float] = []
    f1_scores: List[float] = []
    precision_scores: List[float] = []
    recall_scores: List[float] = []
    reciprocal_ranks: List[float] = []
    complete_evidence: List[float] = []
    null_abstentions: List[float] = []
    null_total = 0
    type_buckets: Dict[str, Dict[str, List[float]]] = {}

    per_question: List[Dict[str, Any]] = []
    for result in results:
        question = by_id.get(str(result.get("question_id")))
        if question is None:
            question = by_number.get(int(result.get("question_number", -1)))
        if question is None:
            raise ValueError(
                "Could not match a result to its source question by question_id "
                "or question_number."
            )

        prediction = str(result.get("generated_answer", ""))
        reference = str(result.get("reference_answer", question.get("answer", "")))
        em = exact_match(prediction, reference)
        f1 = answer_f1(prediction, reference)
        em_scores.append(float(em))
        f1_scores.append(f1)
        question_type = str(
            result.get("question_type") or question.get("question_type") or "unknown"
        )
        bucket = type_buckets.setdefault(question_type, {"em": [], "f1": [], "abstain": []})
        bucket["em"].append(float(em))
        bucket["f1"].append(f1)

        gold_titles = unique_gold_titles(question)
        retrieved = result.get("retrieved_chunks", []) or []
        q_metrics = retrieval_metrics(retrieved, gold_titles)
        if gold_titles:
            precision_scores.append(float(q_metrics["precision_at_k"]))
            recall_scores.append(float(q_metrics["recall_at_k"]))
            reciprocal_ranks.append(float(q_metrics["mrr"]))
            complete_evidence.append(float(bool(q_metrics["complete_evidence"])))
        else:
            null_total += 1
            abstained = float(is_abstention(prediction))
            null_abstentions.append(abstained)
            bucket["abstain"].append(abstained)

        per_question.append({
            "question_id": result.get("question_id"),
            "question_number": result.get("question_number"),
            "exact_match": em,
            "answer_f1": f1,
            "retrieval": q_metrics,
            "is_answerable": bool(gold_titles),
            "abstained": is_abstention(prediction) if not gold_titles else None,
        })

    def mean(values: Sequence[float]) -> float | None:
        return sum(values) / len(values) if values else None

    summary: Dict[str, Any] = {
        "questions_evaluated": len(results),
        "exact_match": mean(em_scores),
        "answer_f1": mean(f1_scores),
        "answerable_questions": len(precision_scores),
        "unanswerable_questions": null_total,
        "precision_at_k_answerable_only": mean(precision_scores),
        "recall_at_k_answerable_only": mean(recall_scores),
        "mrr_answerable_only": mean(reciprocal_ranks),
        "complete_evidence_rate_answerable_only": mean(complete_evidence),
        "null_abstention_rate": mean(null_abstentions),
        "by_question_type": {
            question_type: {
                "questions": len(values["em"]),
                "exact_match": mean(values["em"]),
                "answer_f1": mean(values["f1"]),
                "null_abstention_rate": mean(values["abstain"]),
            }
            for question_type, values in sorted(type_buckets.items())
        },
        "metric_convention": {
            "answer_metrics": "all evaluated questions, including unanswerable questions",
            "retrieval_metrics": "answerable questions only; article-title matching",
            "precision": "relevant retrieved chunks divided by retrieved chunks",
            "recall": "unique supporting article titles retrieved divided by gold titles",
            "mrr": "reciprocal rank of the first retrieved chunk with a gold title",
            "complete_evidence_rate": "fraction of answerable questions for which all unique gold article titles were retrieved",
        },
        "per_question": per_question,
    }

    hhem_scores = [
        result.get("faithfulness_hhem", {}).get("overall_score")
        for result in results
        if isinstance(result.get("faithfulness_hhem"), dict)
        and isinstance(result["faithfulness_hhem"].get("overall_score"), (int, float))
    ]
    if hhem_scores:
        summary["hhem_faithfulness"] = {
            "questions_scored": len(hhem_scores),
            "mean_support_score": mean([float(score) for score in hhem_scores]),
            "interpretation": "model-based context-support signal, not a calibrated probability",
        }
    return summary


def write_metrics(path: Path, summary: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate integrated MultiHopRAG predictions")
    parser.add_argument("results", type=Path)
    parser.add_argument("--questions", type=Path, default=Path("processed/questions.jsonl"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    data = json.loads(args.results.read_text(encoding="utf-8"))
    if not isinstance(data.get("results"), list):
        parser.error("The results JSON must contain a 'results' list")
    questions = read_jsonl(args.questions)
    summary = calculate_metrics(data["results"], questions)
    output_path = args.output or args.results.with_name(args.results.stem + "_metrics.json")
    write_metrics(output_path, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Metrics saved to: {output_path}")


if __name__ == "__main__":
    main()
