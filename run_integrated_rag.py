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
REFORMULATOR_MODEL = "microsoft/deberta-v3-base"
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
        last_done_reason = "unknown"
        for attempt in range(1, self.retries + 1):
            request_body["options"]["num_predict"] = num_predict * (2 ** (attempt - 1))
            try:
                response = requests.post(
                    self.url, json=request_body, timeout=self.timeout
                )
                response.raise_for_status()
                ollama_response = response.json()
                last_done_reason = str(
                    ollama_response.get("done_reason", "unknown")
                )
                raw = ollama_response.get("response", "")
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise ValueError("Ollama response JSON was not an object")
                return parsed
            except (requests.RequestException, ValueError, json.JSONDecodeError) as error:
                last_error = error
                if attempt < self.retries:
                    time.sleep(min(attempt, 3))
        raise RuntimeError(
            f"Ollama did not return valid structured JSON after {self.retries} "
            f"attempts at {self.url}. Check that Ollama is running and model "
            f"{self.model!r} is available. Last error: {last_error}; "
            f"Ollama done_reason: {last_done_reason}"
        )


# DeBERTa is an encoder, not an autoregressive text generator. The query
# reformulator below uses its contextual representations to score first-hop
# evidence sentences against the original question, then extracts salient
# evidence terms to construct an explicit, traceable follow-up query.
QUERY_STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "that",
    "this", "these", "those", "to", "of", "in", "on", "at", "for", "from",
    "by", "with", "about", "as", "into", "over", "after", "before", "between",
    "during", "through", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "has", "have", "had", "who", "what", "when",
    "where", "why", "how", "which", "whom", "whose", "their", "there",
    "they", "them", "its", "his", "her", "she", "he", "it", "we", "you",
    "your", "our", "both", "also", "according", "reported", "report", "said",
    "says", "alleged", "accused", "claim", "claims", "related", "additional",
    "supporting", "evidence", "information", "article", "articles", "document",
    "documents", "individual", "person", "people", "entity", "fact", "facts",
}
WORD_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9'’.-]*|\d{4}")
SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+|[\r\n]+")


def _content_terms(text: str) -> List[str]:
    return [
        match.group(0).strip(".-'’").lower()
        for match in WORD_PATTERN.finditer(text)
        if len(match.group(0).strip(".-'’")) > 2
        and match.group(0).strip(".-'’").lower() not in QUERY_STOP_WORDS
    ]


def split_evidence_sentences(
    chunks: Sequence[Mapping[str, Any]], max_sentences: int = 48
) -> List[Dict[str, str]]:
    """Create bounded title-aware sentence candidates from first-hop chunks."""
    candidates: List[Dict[str, str]] = []
    seen = set()
    for chunk in chunks:
        title = str(chunk.get("title", "")).strip()
        text = str(chunk.get("text", "")).strip()
        if not text:
            continue
        sentences = [part.strip() for part in SENTENCE_PATTERN.split(text) if part.strip()]
        if not sentences:
            sentences = [text]
        # Preserve more than one potentially useful fact per chunk, but cap the
        # number of sentences so reformulation cost stays bounded.
        for sentence in sentences[:6]:
            sentence = re.sub(r"\s+", " ", sentence)
            if len(sentence) < 25:
                continue
            key = re.sub(r"\W+", " ", f"{title} {sentence}").strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            candidates.append({"title": title, "text": sentence})
            if len(candidates) >= max_sentences:
                return candidates
    return candidates


class DebertaQueryReformulator:
    """DeBERTa-v3 evidence-guided, extractive query reformulation.

    DeBERTa-v3-base supplies contextual sentence and token representations.
    It is not prompted as a generator and no Ollama request is used for this
    step. Relevant first-hop sentences are ranked against the original query;
    salient non-query terms are then appended to make a focused second-hop
    search query. This is an unsupervised encoder/heuristic method, not a
    fine-tuned query-generation model.
    """

    def __init__(
        self,
        model_name: str,
        device: torch.device,
        batch_size: int = 16,
        max_length: int = 192,
        max_sentences: int = 48,
    ) -> None:
        if batch_size < 1 or max_length < 8 or max_sentences < 1:
            raise ValueError("Invalid DeBERTa reformulator batch/length settings")
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.max_sentences = max_sentences
        print(f"Loading DeBERTa query reformulator: {model_name} on {device}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        if not getattr(self.tokenizer, "is_fast", False):
            raise RuntimeError(
                "The DeBERTa query reformulator requires a fast tokenizer "
                "because token offsets are used for evidence-term extraction."
            )
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()

    @staticmethod
    def _mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

    def _encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 768), dtype=np.float32)
        vectors: List[np.ndarray] = []
        for offset in range(0, len(texts), self.batch_size):
            batch = list(texts[offset : offset + self.batch_size])
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with torch.inference_mode():
                output = self.model(**encoded)
                pooled = self._mean_pool(output.last_hidden_state, encoded["attention_mask"])
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vectors.append(pooled.detach().cpu().numpy().astype(np.float32, copy=False))
        return np.concatenate(vectors, axis=0)

    def _token_term_scores_batch(
        self,
        texts: Sequence[str],
        question_vector: np.ndarray,
        question_terms: set[str],
    ) -> List[List[tuple[str, float]]]:
        """Rank non-query words by contextual DeBERTa/query-vector similarity.

        All selected evidence sentences are encoded in one batch to avoid a
        separate model forward pass for each sentence.
        """
        if not texts:
            return []
        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets_batch = encoded.pop("offset_mapping").tolist()
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.inference_mode():
            output = self.model(**encoded)
            token_vectors_batch = output.last_hidden_state
        q = torch.as_tensor(
            question_vector, device=self.device, dtype=token_vectors_batch.dtype
        )
        q = torch.nn.functional.normalize(q, p=2, dim=0)

        all_scores: List[List[tuple[str, float]]] = []
        for row, text in enumerate(texts):
            offsets = offsets_batch[row]
            token_vectors = token_vectors_batch[row]
            scores: List[tuple[str, float]] = []
            for match in WORD_PATTERN.finditer(text):
                raw = match.group(0).strip(".-'’")
                term = raw.lower()
                if len(term) <= 2 or term in QUERY_STOP_WORDS or term in question_terms:
                    continue
                token_positions = [
                    i for i, (begin, end) in enumerate(offsets)
                    if end > match.start() and begin < match.end() and end > begin
                ]
                if not token_positions:
                    continue
                word_vector = token_vectors[token_positions].mean(dim=0)
                similarity = torch.nn.functional.cosine_similarity(
                    word_vector.unsqueeze(0), q.unsqueeze(0), dim=1
                ).item()
                scores.append((raw, max(0.0, float(similarity))))
            all_scores.append(scores)
        return all_scores

    def reformulate(
        self,
        question: str,
        first_hop_chunks: Sequence[Mapping[str, Any]],
    ) -> tuple[str, Dict[str, Any]]:
        evidence = split_evidence_sentences(
            first_hop_chunks, max_sentences=self.max_sentences
        )
        if not evidence:
            fallback = f"{question} additional supporting context and related evidence"
            return fallback, {
                "model": self.model_name,
                "method": "deberta_v3_encoder_sentence_ranking_and_term_extraction",
                "selected_evidence": [],
                "added_terms": [],
                "fallback_used": True,
                "fallback_reason": "no usable first-hop sentences",
            }

        question_vector = self._encode_texts([question])[0]
        evidence_texts = [f"{item['title']}. {item['text']}" for item in evidence]
        evidence_vectors = self._encode_texts(evidence_texts)
        similarities = evidence_vectors @ question_vector
        question_terms = set(_content_terms(question))

        scored: List[Dict[str, Any]] = []
        for item, similarity in zip(evidence, similarities):
            terms = set(_content_terms(item["text"]))
            novelty = (
                len(terms - question_terms) / max(1, len(terms))
            )
            # Relevance is primarily DeBERTa semantic similarity. Novelty
            # modestly favors sentences adding facts not stated in the query.
            relevance = max(0.0, float(similarity))
            combined = 0.80 * relevance + 0.20 * novelty
            scored.append({
                "title": item["title"],
                "text": item["text"],
                "deberta_similarity": float(similarity),
                "novelty": float(novelty),
                "selection_score": float(combined),
            })
        scored.sort(key=lambda item: item["selection_score"], reverse=True)

        # Select up to three relevant sentences from different source articles
        # so the follow-up query has a chance to expose another evidence hop.
        selected: List[Dict[str, Any]] = []
        seen_titles = set()
        for item in scored:
            title_key = item["title"].casefold()
            if title_key and title_key in seen_titles:
                continue
            selected.append(item)
            if title_key:
                seen_titles.add(title_key)
            if len(selected) == 3:
                break

        term_scores: Dict[str, tuple[str, float]] = {}
        selected_term_scores = self._token_term_scores_batch(
            [item["text"] for item in selected], question_vector, question_terms
        )
        for sentence_scores in selected_term_scores:
            for raw_term, score in sentence_scores:
                key = raw_term.lower()
                previous = term_scores.get(key)
                if previous is None or score > previous[1]:
                    term_scores[key] = (raw_term, score)

        ranked_terms = sorted(
            term_scores.values(), key=lambda pair: pair[1], reverse=True
        )
        added_terms = [term for term, score in ranked_terms if score > 0.0][:8]

        # If token-level similarity cannot supply terms, use content words from
        # the highest-ranked DeBERTa-selected sentences as a deterministic fallback.
        if not added_terms:
            for item in selected:
                for term in _content_terms(item["text"]):
                    if term not in added_terms and term not in question_terms:
                        added_terms.append(term)
                    if len(added_terms) >= 6:
                        break
                if len(added_terms) >= 6:
                    break

        if added_terms:
            reformulated = (
                f"{question} Find additional supporting evidence involving: "
                f"{', '.join(added_terms)}."
            )
            fallback_used = False
            fallback_reason = None
        else:
            # Always make a distinct second-hop query, even if first-hop
            # evidence is unusually short or overlaps all of the question.
            reformulated = f"{question} additional related evidence and context"
            fallback_used = True
            fallback_reason = "no extractable terms outside the original question"

        trace = {
            "model": self.model_name,
            "method": "deberta_v3_encoder_sentence_ranking_and_term_extraction",
            "selected_evidence": [
                {
                    "title": item["title"],
                    "sentence": item["text"],
                    "deberta_similarity": item["deberta_similarity"],
                    "selection_score": item["selection_score"],
                }
                for item in selected
            ],
            "added_terms": added_terms,
            "fallback_used": fallback_used,
            "fallback_reason": fallback_reason,
        }
        if normalize_answer(reformulated) == normalize_answer(question):
            reformulated += " additional supporting evidence"
            trace["fallback_used"] = True
            trace["fallback_reason"] = "reformulated query matched original query"
        return reformulated, trace


ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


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


def make_output_path(
    output_dir: Path,
    generator_model: str,
    reformulator_model: str,
    hop1_k: int,
    hop2_k: int,
    final_k: int,
    num_questions: int,
    start: int,
) -> Path:
    generator_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", generator_model)
    reformulator_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", reformulator_model)
    name = (
        f"integrated_{reformulator_slug}_h{hop1_k}_h{hop2_k}_final{final_k}_"
        f"{generator_slug}_results_{start}-{start + num_questions - 1}.json"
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
        "pipeline": "two_hop_contriever_deberta_reformulation_minilm_rerank_llama_ollama",
        "retriever_model": args.retriever_model,
        "reformulator_model": args.reformulator_model,
        "reformulation_method": "deberta_v3_encoder_sentence_ranking_and_term_extraction",
        "reformulator_batch_size": args.reformulator_batch_size,
        "reformulator_max_length": args.reformulator_max_length,
        "reranker_model": args.reranker_model,
        "llm_model": args.llm_model,
        "hop1_k": args.hop1_k,
        "hop2_k": args.hop2_k,
        "final_k": args.final_k,
        "question_start": question_start,
        "num_questions_requested": num_to_run,
        "device": args.device,
        "ollama_url": args.ollama_url,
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
        output_dir,
        args.llm_model,
        args.reformulator_model,
        args.hop1_k,
        args.hop2_k,
        args.final_k,
        num_to_run,
        question_start,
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
    reformulator = DebertaQueryReformulator(
        model_name=args.reformulator_model,
        device=device,
        batch_size=args.reformulator_batch_size,
        max_length=args.reformulator_max_length,
    )
    reranker = CrossEncoderReranker(
        model_name=args.reranker_model,
        batch_size=args.rerank_batch_size,
        max_length=args.reranker_max_length,
        device=device,
    )
    # Ollama is used only for final answer generation; query reformulation is
    # performed by DeBERTa locally.
    answer_ollama = OllamaJSONClient(
        model=args.llm_model,
        url=args.ollama_url,
        num_ctx=args.num_context,
        timeout=args.ollama_timeout,
    )

    print("\nIntegrated multi-hop RAG configuration")
    print(json.dumps(config, indent=2))
    print(f"Loaded {len(questions)} questions, {len(chunks)} chunks, "
          f"embeddings {embeddings.shape}")
    print("Hop 1 candidates:", args.hop1_k)
    print("Query reformulation:", args.reformulator_model, "(encoder-based evidence ranking + term extraction)")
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
        follow_up_query, reformulation_trace = reformulator.reformulate(
            question, hop1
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
            "retrieval_strategy": "two_hop_contriever_deberta_query_reformulation_then_minilm_reranking",
            "hop1_candidate_count": len(hop1),
            "hop2_candidate_count": len(hop2),
            "merged_unique_candidate_count": len(candidates),
            "reformulated_query": follow_up_query,
            "query_reformulation": reformulation_trace,
            "retrieval_rounds": rounds,
            "retrieved_chunks": compact_final,
        }
        results.append(result)
        results.sort(key=lambda item: int(item["question_number"]))

        payload = {
            "config": config,
            "questions_evaluated": len(results),
            "retriever": args.retriever_model,
            "reformulator": args.reformulator_model,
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

    # Release Contriever, DeBERTa, and MiniLM weights before loading HHEM.
    # This is particularly important on Apple MPS / smaller GPUs, where
    # keeping several encoder models resident can exhaust device memory.
    del retriever
    del reformulator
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
            "Run the integrated two-hop Contriever -> DeBERTa query reformulation -> "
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
    parser.add_argument("--reformulator-model", default=REFORMULATOR_MODEL,
                        help="DeBERTa encoder used to rank first-hop evidence and extract follow-up query terms")
    parser.add_argument("--reformulator-batch-size", type=int, default=16)
    parser.add_argument("--reformulator-max-length", type=int, default=192)
    parser.add_argument("--reranker-model", default=RERANKER_MODEL)
    parser.add_argument("--rerank-batch-size", type=int, default=8)
    parser.add_argument("--reranker-max-length", type=int, default=512)
    parser.add_argument("--llm-model", default="llama3:8b")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--ollama-timeout", type=int, default=600)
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
        "reformulator_batch_size", "reformulator_max_length",
        "rerank_batch_size", "reranker_max_length", "ollama_timeout",
        "num_context", "num_predict", "hhem_batch_size",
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
