#!/usr/bin/env python3
"""Integrated two-hop Contriever + MiniLM reranking + Llama/Ollama RAG.

This runner combines the iterative retrieval controller from the
``iterative-retrieval`` branch with the cross-encoder and HHEM modules from
``llama_3.2``.  It expects the branch's existing processed/ artifacts.
"""
from __future__ import annotations

import argparse
import json
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import requests
import torch
from transformers import AutoModel, AutoTokenizer

from reranker import CrossEncoderReranker
from eval_integrated import calculate_metrics, write_metrics

RETRIEVER_MODEL = "facebook/contriever-msmarco"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
HHEM_MODEL = "vectara/hallucination_evaluation_model"
DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file not found: {path}")
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            records.append(item)
    return records


def atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    temp_path.replace(path)


def choose_device(torch_module: Any, requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch_module.cuda.is_available():
        return torch.device("cuda")
    if (
        hasattr(torch_module.backends, "mps")
        and torch_module.backends.mps.is_available()
    ):
        return torch.device("mps")
    return torch.device("cpu")


def normalize_answer(text: Any) -> str:
    value = str(text or "").lower()
    value = "".join(char for char in value if char not in string.punctuation)
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    return " ".join(value.split())


def answer_f1(prediction: str, reference: str) -> float:
    predicted = normalize_answer(prediction).split()
    expected = normalize_answer(reference).split()
    if not predicted or not expected:
        return float(predicted == expected)
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    if not overlap:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2.0 * precision * recall / (precision + recall)


def format_context(chunks: Sequence[Mapping[str, Any]]) -> str:
    return "\n\n".join(
        f"[Evidence {rank}]\n"
        f"Title: {chunk.get('title', '')}\n"
        f"Content: {chunk.get('text', '')}"
        for rank, chunk in enumerate(chunks, 1)
    )


class OllamaJSONClient:
    def __init__(
        self,
        model: str,
        url: str,
        num_ctx: int,
        timeout: int = 600,
        retries: int = 3,
    ) -> None:
        self.model = model
        self.url = url
        self.num_ctx = num_ctx
        self.timeout = timeout
        self.retries = retries

    def generate(
        self,
        prompt: str,
        schema: Mapping[str, Any],
        num_predict: int,
    ) -> Dict[str, Any]:
        request_body = {
            "model": self.model,
            "prompt": prompt,
            "format": dict(schema),
            "stream": False,
            "options": {
                "temperature": 0,
                "num_ctx": self.num_ctx,
                "num_predict": num_predict,
            },
        }
        last_error: Exception | None = None
        last_raw = ""
        last_done_reason = None
        current_num_predict = num_predict
        for attempt in range(1, self.retries + 1):
            try:
                attempt_body = {
                    **request_body,
                    "options": {
                        **request_body["options"],
                        "num_predict": current_num_predict,
                    },
                }
                response = requests.post(
                    self.url, json=attempt_body, timeout=self.timeout
                )
                response.raise_for_status()
                response_data = response.json()
                raw = response_data.get("response", "")
                last_raw = raw if isinstance(raw, str) else ""
                last_done_reason = response_data.get("done_reason")
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise ValueError("Ollama response JSON was not an object")
                return parsed
            except json.JSONDecodeError as error:
                last_error = error
                if attempt < self.retries:
                    current_num_predict *= 2
                    time.sleep(min(attempt, 3))
            except (requests.RequestException, ValueError) as error:
                last_error = error
                if attempt < self.retries:
                    time.sleep(min(attempt, 3))
        details = f"Last error: {last_error}"
        if last_done_reason is not None:
            details += f"; Ollama done_reason={last_done_reason!r}"
        if last_raw:
            details += f"; response preview={last_raw[:160]!r}"
        raise RuntimeError(
            f"Ollama did not return valid structured JSON after {self.retries} "
            f"attempts at {self.url} for model {self.model!r}. {details}"
        )


def build_reformulation_prompt(
    original_question: str,
    previous_queries: Sequence[str],
    first_hop_chunks: Sequence[Mapping[str, Any]],
) -> str:
    return f"""You are a retrieval assistant for multi-document question answering.

ORIGINAL QUESTION:
{original_question}

PREVIOUS SEARCH QUERIES:
{json.dumps(list(previous_queries), ensure_ascii=False)}

FIRST-HOP RETRIEVED EVIDENCE:
{format_context(first_hop_chunks)}

TASK:
1. Identify what fact, entity, relation, or supporting detail is still missing
   to answer the ORIGINAL QUESTION.
2. Write ONE concise, self-contained follow-up search query for that missing
   information. It must be useful for retrieving a different supporting article.
3. Use only entities and facts grounded in the question or first-hop evidence.
4. Do not answer the original question and do not invent facts.
5. Do not repeat a previous query. Return a second-hop query even when the
   first-hop passages appear relevant.

Return JSON with exactly one string field named "reformulated_query".
"""


REFORMULATION_SCHEMA = {
    "type": "object",
    "properties": {"reformulated_query": {"type": "string"}},
    "required": ["reformulated_query"],
    "additionalProperties": False,
}
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


def reformulate_query(
    question: str,
    first_hop_chunks: Sequence[Mapping[str, Any]],
    ollama: OllamaJSONClient,
    num_predict: int,
) -> str:
    data = ollama.generate(
        build_reformulation_prompt(question, [question], first_hop_chunks),
        REFORMULATION_SCHEMA,
        num_predict=num_predict,
    )
    candidate = str(data.get("reformulated_query", "")).strip()
    if not candidate or normalize_answer(candidate) == normalize_answer(question):
        candidate = f"Find additional supporting evidence for: {question}"
    return candidate


def build_answer_prompt(question: str, final_chunks: Sequence[Mapping[str, Any]]) -> str:
    return f"""Answer the question using ONLY the retrieved documents below.
Combine facts from different documents when the question requires multiple hops.
Do not use outside knowledge or make assumptions.

Return a SHORT answer only:
- Person or organization: return its name only.
- Yes/no question: return exactly Yes or No.
- If the retrieved evidence is insufficient or contradictory, return exactly
  "Insufficient information.". Do not guess.
- Do not include reasoning, citations, or introductory wording.

RETRIEVED DOCUMENTS:
{format_context(final_chunks)}

QUESTION:
{question}

Return valid JSON with exactly one string field named "answer".
"""


def generate_answer(
    question: str,
    final_chunks: Sequence[Mapping[str, Any]],
    ollama: OllamaJSONClient,
    num_predict: int,
) -> str:
    data = ollama.generate(
        build_answer_prompt(question, final_chunks),
        ANSWER_SCHEMA,
        num_predict=num_predict,
    )
    answer = str(data.get("answer", "")).strip()
    if not answer:
        raise RuntimeError("Ollama returned an empty answer string")
    return answer


class IntegratedRetriever:
    def __init__(
        self,
        chunks: Sequence[Mapping[str, Any]],
        embeddings: np.ndarray,
        model_name: str,
        device: torch.device,
        max_length: int = 512,
    ) -> None:
        self.chunks = chunks
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        if self.embeddings.ndim != 2:
            raise ValueError("Embedding matrix must be two-dimensional")
        if len(self.chunks) != self.embeddings.shape[0]:
            raise ValueError(
                "Embedding row count does not match processed/chunks.jsonl. "
                "Use the chunks and embeddings from the same branch/checkpoint."
            )
        self.device = device
        self.max_length = max_length
        print(f"Loading Contriever encoder: {model_name} on {device}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()

    def encode(self, text: str) -> np.ndarray:
        encoded = self.tokenizer(
            [text],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.inference_mode():
            output = self.model(**encoded)
            mask = encoded["attention_mask"].unsqueeze(-1)
            vector = (output.last_hidden_state * mask).sum(dim=1) / mask.sum(
                dim=1
            ).clamp(min=1)
        return vector[0].detach().cpu().numpy().astype(np.float32, copy=False)

    def retrieve(self, query: str, top_k: int, hop: int) -> List[Dict[str, Any]]:
        query_vector = self.encode(query)
        scores = self.embeddings @ query_vector
        k = min(max(int(top_k), 1), len(self.chunks))
        if k == len(self.chunks):
            indices = np.argsort(scores)[::-1]
        else:
            pool = np.argpartition(scores, -k)[-k:]
            indices = pool[np.argsort(scores[pool])[::-1]]
        retrieved: List[Dict[str, Any]] = []
        for index in indices:
            source = self.chunks[int(index)]
            retrieved.append(
                {
                    "chunk_index": int(index),
                    "chunk_id": source.get("chunk_id", f"chunk_{int(index)}"),
                    "document_id": source.get("document_id"),
                    "title": str(source.get("title", "")),
                    "url": source.get("url"),
                    "source": source.get("source"),
                    "text": str(source.get("text", "")),
                    "score": float(scores[int(index)]),
                    "hop": int(hop),
                    "query": query,
                }
            )
        return retrieved


def merge_and_deduplicate(
    hop1: Sequence[Mapping[str, Any]],
    hop2: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Deduplicate by stable chunk index and retain evidence provenance."""
    merged: Dict[int, Dict[str, Any]] = {}
    for hop_number, retrieved in ((1, hop1), (2, hop2)):
        for candidate in retrieved:
            index = int(candidate["chunk_index"])
            if index not in merged:
                merged[index] = {
                    **dict(candidate),
                    "retrieval_hops": [],
                    "hop_scores": {},
                    "retrieval_queries": [],
                }
            item = merged[index]
            if hop_number not in item["retrieval_hops"]:
                item["retrieval_hops"].append(hop_number)
            item["hop_scores"][str(hop_number)] = float(candidate["score"])
            if candidate.get("query") not in item["retrieval_queries"]:
                item["retrieval_queries"].append(candidate.get("query"))
            # Keep the strongest dense score as metadata only. Final ordering
            # is determined exclusively by the cross-encoder below.
            item["score"] = max(float(item.get("score", float("-inf"))), float(candidate["score"]))
    return list(merged.values())


def compact_chunk(candidate: Mapping[str, Any], rerank_rank: int) -> Dict[str, Any]:
    """Store enough metadata for evaluation/HHEM without duplicating chunk text."""
    keep = (
        "chunk_index",
        "chunk_id",
        "document_id",
        "title",
        "url",
        "source",
        "score",
        "reranker_score",
        "retrieval_hops",
        "hop_scores",
        "retrieval_queries",
    )
    item = {key: candidate[key] for key in keep if key in candidate}
    item["rerank_rank"] = rerank_rank
    return item


def make_output_path(output_dir: Path, model: str, hop1_k: int, hop2_k: int,
                     final_k: int, num_questions: int, start: int) -> Path:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
    name = (
        f"integrated_h{hop1_k}_h{hop2_k}_final{final_k}_"
        f"{slug}_results_{start}-{start + num_questions - 1}.json"
    )
    return output_dir / name


def run(args: argparse.Namespace) -> Path:
    base_dir = Path(__file__).resolve().parent
    questions_path = args.questions or base_dir / "processed" / "questions.jsonl"
    chunks_path = args.chunks or base_dir / "processed" / "chunks.jsonl"
    embeddings_path = args.embeddings or base_dir / "processed" / "contriever_embeddings.npy"
    output_dir = args.output_dir or base_dir / "processed"

    questions = read_jsonl(questions_path)
    chunks = read_jsonl(chunks_path)
    embeddings = np.load(embeddings_path, allow_pickle=False)
    if len(chunks) == 0 or len(questions) == 0:
        raise ValueError("Question and chunk files must not be empty")
    if embeddings.shape[0] != len(chunks):
        raise ValueError(
            f"Embedding rows ({embeddings.shape[0]}) != chunk rows ({len(chunks)}). "
            "Do not mix artifacts from different branches."
        )
    if embeddings.shape[1] != 768:
        print(
            f"Warning: expected 768-dimensional Contriever vectors; found "
            f"{embeddings.shape[1]}", file=sys.stderr
        )

    start_index = args.question_start - 1
    if start_index >= len(questions):
        raise ValueError("--question-start is beyond the available dataset")
    selected_questions = questions[start_index : start_index + args.num_questions]
    question_start = start_index + 1
    if not selected_questions:
        raise ValueError("No questions selected for this run")
    num_to_run = len(selected_questions)

    config = {
        "pipeline": "two_hop_contriever_merge_minilm_rerank_llama_ollama",
        "retriever_model": args.retriever_model,
        "reranker_model": args.reranker_model,
        "llm_model": args.llm_model,
        "hop1_k": args.hop1_k,
        "hop2_k": args.hop2_k,
        "final_k": args.final_k,
        "question_start": question_start,
        "num_questions_requested": num_to_run,
        "device": args.device,
        "ollama_url": args.ollama_url,
        "reformulation_num_ctx": args.reformulation_num_ctx,
        "query_num_predict": args.query_num_predict,
        "answer_num_ctx": args.num_context,
        "answer_num_predict": args.num_predict,
        "rerank_batch_size": args.rerank_batch_size,
        "reranker_max_length": args.reranker_max_length,
        "hhem_model": args.hhem_model if not args.skip_hhem else None,
        "hhem_batch_size": args.hhem_batch_size if not args.skip_hhem else None,
        "hhem_device": args.hhem_device if not args.skip_hhem else None,
        "hhem_threshold": args.hhem_threshold if not args.skip_hhem else None,
    }
    output_path = args.output or make_output_path(
        output_dir, args.llm_model, args.hop1_k, args.hop2_k,
        args.final_k, num_to_run, question_start
    )

    results: List[Dict[str, Any]] = []
    if output_path.exists() and not args.overwrite:
        existing = json.loads(output_path.read_text(encoding="utf-8"))
        if existing.get("config") != config:
            raise ValueError(
                f"Existing output has a different configuration: {output_path}. "
                "Choose another --output path or pass --overwrite."
            )
        results = existing.get("results", [])
        if not isinstance(results, list):
            raise ValueError("Existing output has an invalid results field")
        print(f"Resuming from {len(results)} saved question(s): {output_path}")

    completed = {int(item["question_number"]) for item in results}
    expected_numbers = set(range(question_start, question_start + num_to_run))
    if not completed.issubset(expected_numbers):
        raise ValueError("Existing output contains question numbers outside this run")

    device = choose_device(torch, args.device)
    retriever = IntegratedRetriever(
        chunks, embeddings, args.retriever_model, device=device
    )
    reranker = CrossEncoderReranker(
        model_name=args.reranker_model,
        batch_size=args.rerank_batch_size,
        max_length=args.reranker_max_length,
        device=device,
    )
    ollama = OllamaJSONClient(
        model=args.llm_model,
        url=args.ollama_url,
        num_ctx=args.reformulation_num_ctx,
        timeout=args.ollama_timeout,
    )

    print("\nIntegrated multi-hop RAG configuration")
    print(json.dumps(config, indent=2))
    print(f"Loaded {len(questions)} questions, {len(chunks)} chunks, "
          f"embeddings {embeddings.shape}")
    print("Hop 1 candidates:", args.hop1_k)
    print("Hop 2 candidates:", args.hop2_k)
    print("Merged candidates are deduplicated by chunk_index")
    print("Cross-encoder scores are computed against the original question")
    print("Final context size:", args.final_k)

    for offset, question_item in enumerate(selected_questions):
        question_number = question_start + offset
        if question_number in completed:
            continue
        question = str(question_item["query"])
        reference = str(question_item.get("answer", ""))
        question_id = question_item.get("question_id", f"q_{question_number - 1:04d}")

        # Stage 1: first retrieval with the original question.
        hop1 = retriever.retrieve(question, args.hop1_k, hop=1)

        # Stage 2: evidence-aware query reformulation, then second retrieval.
        follow_up_query = reformulate_query(
            question, hop1, ollama, args.query_num_predict
        )
        hop2 = retriever.retrieve(follow_up_query, args.hop2_k, hop=2)

        # Stage 3: merge and deduplicate by stable chunk index.
        candidates = merge_and_deduplicate(hop1, hop2)
        if not candidates:
            raise RuntimeError(f"No candidates retrieved for question {question_number}")

        # Stage 4: rank the merged candidates against the ORIGINAL question.
        ranked_candidates = reranker.rerank(question, candidates)
        final_chunks = ranked_candidates[: min(args.final_k, len(ranked_candidates))]
        if not final_chunks:
            raise RuntimeError(f"Reranker returned no final chunks for question {question_number}")

        # Stage 5: answer using only the selected evidence.
        answer_ollama = OllamaJSONClient(
            model=args.llm_model,
            url=args.ollama_url,
            num_ctx=args.num_context,
            timeout=args.ollama_timeout,
        )
        prediction = generate_answer(
            question, final_chunks, answer_ollama, args.num_predict
        )

        em = int(normalize_answer(prediction) == normalize_answer(reference))
        f1 = answer_f1(prediction, reference)
        rounds = [
            {
                "hop": 1,
                "query": question,
                "retrieved_chunk_indices": [c["chunk_index"] for c in hop1],
                "new_unique_chunks": len(hop1),
            },
            {
                "hop": 2,
                "query": follow_up_query,
                "retrieved_chunk_indices": [c["chunk_index"] for c in hop2],
                "new_unique_chunks": len({c["chunk_index"] for c in hop1 + hop2}) - len(hop1),
            },
        ]
        compact_final = [
            compact_chunk(candidate, rank)
            for rank, candidate in enumerate(final_chunks, 1)
        ]

        result = {
            "question_number": question_number,
            "question_id": question_id,
            "question_type": question_item.get("question_type"),
            "question": question,
            "reference_answer": reference,
            "generated_answer": prediction,
            "exact_match": em,
            "answer_f1": f1,
            "retrieval_strategy": "two_hop_contriever_query_reformulation_then_minilm_reranking",
            "hop1_candidate_count": len(hop1),
            "hop2_candidate_count": len(hop2),
            "merged_unique_candidate_count": len(candidates),
            "reformulated_query": follow_up_query,
            "retrieval_rounds": rounds,
            "retrieved_chunks": compact_final,
        }
        results.append(result)
        results.sort(key=lambda item: int(item["question_number"]))

        payload = {
            "config": config,
            "questions_evaluated": len(results),
            "retriever": args.retriever_model,
            "reranker": args.reranker_model,
            "generator": args.llm_model,
            "results": results,
        }
        atomic_write_json(output_path, payload)

        print(
            f"[{len(results)}/{num_to_run}] Q{question_number} | "
            f"unique candidates={len(candidates)} | final={len(final_chunks)} | "
            f"EM={em} | F1={f1:.3f}"
        )

    # Release the retrieval and reranker weights before loading HHEM. This is
    # particularly important on Apple MPS / smaller GPUs, where keeping all
    # three encoder models resident can exhaust device memory.
    del retriever
    del reranker
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()

    # Stage 6: HHEM faithfulness check (non-generative, local model).
    evaluation_input = output_path
    if not args.skip_hhem:
        try:
            from faithfulness_hhem import evaluate_results_file
        except ImportError as error:
            raise RuntimeError(
                "HHEM was requested but faithfulness_hhem.py is missing. "
                "Use the llama_3.2 branch as the base branch, or pass --skip-hhem."
            ) from error
        print("\nRunning HHEM faithfulness evaluation...")
        evaluation_input = evaluate_results_file(
            results_path=output_path,
            output_dir=output_dir / "faithfulness_hhem",
            chunks_path=chunks_path,
            model_id=args.hhem_model,
            batch_size=args.hhem_batch_size,
            device=args.hhem_device,
            threshold=args.hhem_threshold,
        )
        print(f"HHEM-enriched results saved to: {evaluation_input}")

    # Stage 7: compute answer and retrieval evaluation metrics.
    enriched = json.loads(evaluation_input.read_text(encoding="utf-8"))
    # Results carry absolute question numbers and stable question IDs. Pass the
    # complete source question list so non-default --question-start ranges are
    # also evaluated against the correct annotations.
    summary = calculate_metrics(enriched.get("results", []), questions)
    summary["pipeline_config"] = config
    if isinstance(enriched.get("faithfulness_hhem_summary"), dict):
        summary["faithfulness_hhem"] = enriched["faithfulness_hhem_summary"]
    metrics_path = output_path.with_name(output_path.stem + "_metrics.json")
    write_metrics(metrics_path, summary)
    print("\nEvaluation summary")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved predictions: {output_path}")
    print(f"Saved metrics: {metrics_path}")
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the integrated two-hop Contriever -> query reformulation -> "
            "second retrieval -> MiniLM reranking -> Llama 3 answer -> "
            "retrieval/answer evaluation -> HHEM faithfulness workflow."
        )
    )
    parser.add_argument("--num-questions", type=int, default=10)
    parser.add_argument("--question-start", type=int, default=1,
                        help="1-based first question number")
    parser.add_argument("--hop1-k", type=int, default=10)
    parser.add_argument("--hop2-k", type=int, default=15)
    parser.add_argument("--final-k", type=int, default=8)
    parser.add_argument("--retriever-model", default=RETRIEVER_MODEL)
    parser.add_argument("--reranker-model", default=RERANKER_MODEL)
    parser.add_argument("--rerank-batch-size", type=int, default=8)
    parser.add_argument("--reranker-max-length", type=int, default=512)
    parser.add_argument("--llm-model", default="llama3:8b")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--ollama-timeout", type=int, default=600)
    parser.add_argument("--reformulation-num-ctx", type=int, default=8192)
    parser.add_argument("--query-num-predict", type=int, default=256)
    parser.add_argument("--num-context", type=int, default=4096)
    parser.add_argument("--num-predict", type=int, default=64)
    parser.add_argument("--device", default="auto",
                        choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--hhem-model", default=HHEM_MODEL)
    parser.add_argument("--hhem-batch-size", type=int, default=4)
    parser.add_argument("--hhem-device", default=None,
                        help="Optional HHEM device override: cpu, cuda, or mps")
    parser.add_argument("--hhem-threshold", type=float, default=None,
                        help="Optional descriptive threshold; raw HHEM scores remain saved")
    parser.add_argument("--skip-hhem", action="store_true",
                        help="Skip HHEM; answer and retrieval metrics still run")
    parser.add_argument("--questions", type=Path, default=None)
    parser.add_argument("--chunks", type=Path, default=None)
    parser.add_argument("--embeddings", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite an existing output instead of resuming")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    for name in (
        "num_questions", "question_start", "hop1_k", "hop2_k", "final_k",
        "rerank_batch_size", "reranker_max_length", "ollama_timeout",
        "reformulation_num_ctx", "query_num_predict", "num_context", "num_predict",
        "hhem_batch_size",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be a positive integer")
    if args.hhem_threshold is not None and not 0.0 <= args.hhem_threshold <= 1.0:
        parser.error("--hhem-threshold must be between 0 and 1")
    try:
        run(args)
    except (FileNotFoundError, ValueError, RuntimeError, requests.RequestException) as error:
        parser.exit(2, f"run_integrated_rag: error: {error}\n")


if __name__ == "__main__":
    main()
