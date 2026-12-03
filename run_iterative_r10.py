import argparse
import json
import re
import string
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import torch
from transformers import AutoTokenizer, AutoModel


parser = argparse.ArgumentParser(description="Iterative Contriever + Ollama")
parser.add_argument("--num-questions", type=int, default=1)
parser.add_argument("--top-k", type=int, default=10,
                    help="Chunks retrieved by each retrieval hop")
parser.add_argument("--final-k", type=int, default=8,
                    help="Number of final chunks sent to Llama 3")
parser.add_argument("--iterations", type=int, default=2,
                    help="Number of retrieval hops (minimum 2)")
parser.add_argument("--embed-batch-size", type=int, default=32,
                    help="Number of questions embedded per Contriever batch")
parser.add_argument("--workers", type=int, default=2,
                    help="Number of concurrent Ollama workers")
parser.add_argument("--llm-model", type=str, default="llama3:8b",
                    help="Ollama model used for query reformulation and answer generation")
args = parser.parse_args()

NUM_QUESTIONS = args.num_questions
TOP_K = args.top_k
FINAL_K = args.final_k
ITERATIONS = args.iterations
EMBED_BATCH_SIZE = args.embed_batch_size
WORKERS = args.workers
LLM_NAME = args.llm_model

if (
    NUM_QUESTIONS < 1
    or TOP_K < 1
    or FINAL_K < 1
    or ITERATIONS < 2
    or EMBED_BATCH_SIZE < 1
    or WORKERS < 1
):
    parser.error(
        "All parameters must be positive, and iterations must be at least 2."
    )

MODEL_NAME = "facebook/contriever-msmarco"
PROCESSED = Path(__file__).resolve().parent / "processed"

with open(PROCESSED / "questions.jsonl", encoding="utf-8") as f:
    questions = [json.loads(line) for line in f]
with open(PROCESSED / "chunks.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]

embeddings = np.load(PROCESSED / "contriever_embeddings.npy")
assert len(embeddings) == len(chunks)

NUM_QUESTIONS = min(NUM_QUESTIONS, len(questions))
TOP_K = min(TOP_K, len(chunks))

print("Total questions available:", len(questions))
print("Questions to evaluate:", NUM_QUESTIONS)
print("Top-K per round:", TOP_K)
print("Max iterations:", ITERATIONS)
print("Embedding shape:", embeddings.shape)

print("\nLoading Contriever-MSMARCO...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = model.to(device)
model.eval()
embed_lock = threading.Lock()


def ollama_generate(prompt, schema, num_predict=180):
    for attempt in range(1, 4):
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": LLM_NAME,
                "prompt": prompt,
                "format": schema,
                "stream": False,
                "options": {
                    "temperature": 0,
                    "num_ctx": 8192,
                    "num_predict": num_predict,
                },
            },
            timeout=600,
        )
        response.raise_for_status()
        raw = response.json()["response"]
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            print(f"Invalid JSON, attempt {attempt}/3: {raw[:300]}")
    raise RuntimeError("Llama 3 failed to return valid JSON after 3 attempts")


def embed_question(question):
    with embed_lock:
        inputs = tokenizer(
            [question], padding=True, truncation=True,
            max_length=512, return_tensors="pt",
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            mask = inputs["attention_mask"].unsqueeze(-1)
            embedding = (
                (outputs.last_hidden_state * mask).sum(dim=1)
                / mask.sum(dim=1).clamp(min=1)
            )
        return embedding.cpu().numpy()[0]


def embed_questions(question_texts):
    with embed_lock:
        batch_embeddings = []
        for i in range(0, len(question_texts), EMBED_BATCH_SIZE):
            batch = question_texts[i:i + EMBED_BATCH_SIZE]
            inputs = tokenizer(
                batch, padding=True, truncation=True,
                max_length=512, return_tensors="pt",
            )
            inputs = {key: value.to(device) for key, value in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
                mask = inputs["attention_mask"].unsqueeze(-1)
                batch_embedding = (
                    (outputs.last_hidden_state * mask).sum(dim=1)
                    / mask.sum(dim=1).clamp(min=1)
                )
            batch_embeddings.extend(batch_embedding.cpu().numpy())
        return batch_embeddings


def retrieve(query, query_vector=None):
    if query_vector is None:
        query_vector = embed_question(query)
    scores = embeddings @ query_vector
    indices = np.argsort(scores)[::-1][:TOP_K]
    return [
        {
            "chunk_index": int(index),
            "title": chunks[int(index)]["title"],
            "text": chunks[int(index)]["text"],
            "score": float(scores[index]),
        }
        for index in indices
    ]


def format_context(retrieved):
    return "\n\n".join(
        f"[Document {i}]\nTitle: {chunk['title']}\nContent: {chunk['text']}"
        for i, chunk in enumerate(retrieved, 1)
    )


def reformulate_query(original_question, previous_queries, retrieved):
    context = format_context(retrieved)

    prompt = f"""You are a retrieval assistant for multi-hop question answering.

ORIGINAL QUESTION:
{original_question}

PREVIOUS QUERIES:
{json.dumps(previous_queries, ensure_ascii=False)}

FIRST-HOP EVIDENCE:
{context}

Task:
1. Generate ONE focused follow-up search query.
2. Use the evidence to identify a missing fact, entity, relation,
   or additional supporting information.
3. Always generate a second query, even if the first-hop
   evidence appears sufficient.
4. Do not simply repeat an earlier query.
5. Do not invent facts or entities.
6. Keep the query concise and self-contained.

Return JSON containing exactly the field reformulated_query.
"""

    schema = {
        "type": "object",
        "properties": {
            "reformulated_query": {"type": "string"}
        },
        "required": ["reformulated_query"],
        "additionalProperties": False,
    }

    data = ollama_generate(prompt, schema, num_predict=256)

    return str(data["reformulated_query"]).strip()

def generate_answer(question, retrieved):
    context = format_context(retrieved)
    prompt = f"""Answer the question using only the retrieved documents.

Combine evidence from different documents when needed.

Return a SHORT answer:
- For a person, return only their name.
- For a company, return only its name.
- For a Yes/No question, return only Yes or No.
- Do not include explanations or introductory phrases.
- If evidence is insufficient, return Insufficient evidence.
- Do not guess.

RETRIEVED DOCUMENTS:
{context}

QUESTION:
{question}

Return ONLY valid JSON containing the field "answer".
The answer must be extremely short.
For Yes/No questions, return exactly "Yes" or "No".
For entity questions, return only the entity name.
Do not provide explanations or reasoning.
Example: {{"answer": "Yes"}}
"""
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    data = ollama_generate(prompt, schema, num_predict=256)
    answer = str(data["answer"])
    if not answer.strip():
        raise RuntimeError("Llama 3 returned an empty answer")
    return answer.strip()


def normalize_answer(text):
    text = str(text or "").lower()
    text = "".join(char for char in text if char not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction, reference):
    return int(normalize_answer(prediction) == normalize_answer(reference))


def calculate_f1(prediction, reference):
    pred_tokens = normalize_answer(prediction).split()
    ref_tokens = normalize_answer(reference).split()
    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)
    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def iterative_retrieve(original_question, query_vector=None):
    current_query = original_question
    current_query_vector = query_vector
    queries = [original_question]
    merged = {}
    rounds = []

    for round_number in range(1, ITERATIONS + 1):
        retrieved = retrieve(current_query, current_query_vector)
        new_chunk_count = 0

        for chunk in retrieved:
            index = chunk["chunk_index"]
            if index not in merged:
                new_chunk_count += 1
            if index not in merged or chunk["score"] > merged[index]["score"]:
                merged[index] = chunk

        round_info = {
            "hop": round_number,
            "round": round_number,
            "query": current_query,
            "retrieved_chunk_indices": [c["chunk_index"] for c in retrieved],
            "new_unique_chunks": new_chunk_count,
        }
        rounds.append(round_info)

        if round_number == ITERATIONS:
            round_info["stopped"] = "maximum_hops_reached"
            break


        reformulated = reformulate_query(
            original_question, queries, list(merged.values())
)

        previous_normalized = {
            normalize_answer(q) for q in queries
        }

        if (
            not reformulated
            or normalize_answer(reformulated) in previous_normalized
        ):
            reformulated = (
                f"Find additional supporting evidence for: {original_question}"
            )

        round_info["reformulated_query"] = reformulated

        current_query = reformulated
        current_query_vector = None
        queries.append(reformulated)        

    final_chunks = sorted(
        merged.values(),
        key=lambda c: c["score"],
        reverse=True
    )[:FINAL_K]

    return final_chunks, rounds


results = []


model_tag = re.sub(r"[^A-Za-z0-9_-]+", "_", LLM_NAME)

output_file = (
    PROCESSED
    / f"iterative_r{TOP_K}_i{ITERATIONS}_f{FINAL_K}_{model_tag}_results_{NUM_QUESTIONS}q.json"
)

print("Embedding batch size:", EMBED_BATCH_SIZE)
print("Ollama workers:", WORKERS)
print("LLM model:", LLM_NAME)

if output_file.exists():
    with open(output_file, "r", encoding="utf-8") as f:
        saved_data = json.load(f)
    if (
        saved_data["top_k"] != TOP_K
        or saved_data["iterations"] != ITERATIONS
        or saved_data.get("final_k") != FINAL_K
        or saved_data.get("model") != LLM_NAME
    ):
        raise ValueError("Saved results use different retrieval or LLM settings")
    results = saved_data["results"]
    print("Resuming after", len(results), "completed questions")

pending = [
    (i, item)
    for i, item in enumerate(questions[:NUM_QUESTIONS], 1)
    if i > len(results)
]

pending_question_texts = [item["query"] for _, item in pending]
pending_question_embeddings = embed_questions(pending_question_texts)


def evaluate_question(i, item, query_vector):
    question = item["query"]
    reference = item["answer"]
    retrieved, rounds = iterative_retrieve(question, query_vector)
    prediction = generate_answer(question, retrieved)
    em = exact_match(prediction, reference)
    f1 = calculate_f1(prediction, reference)

    return {
        "question_number": i,
        "question": question,
        "reference_answer": reference,
        "generated_answer": prediction,
        "exact_match": em,
        "answer_f1": f1,
        "retrieval_rounds": rounds,
        "retrieved_chunks": [
            {
                "chunk_index": c["chunk_index"],
                "title": c["title"],
                "retrieval_score": c["score"],
            }
            for c in retrieved
        ],
    }


with ThreadPoolExecutor(max_workers=WORKERS) as executor:
    evaluations = executor.map(
        evaluate_question,
        [i for i, _ in pending],
        [item for _, item in pending],
        [pending_question_embeddings[i] for i in range(len(pending))],
    )

    for offset, result in enumerate(evaluations, 1):
        print(f"\n========== QUESTION {result['question_number']}/{NUM_QUESTIONS} ==========")
        print("Question:", result["question"])
        print("Retrieval rounds:")
        for retrieval_round in result["retrieval_rounds"]:
            print(" ", retrieval_round)
        print("Generated answer:", result["generated_answer"])
        print("Correct answer:", result["reference_answer"])
        print("Exact Match:", result["exact_match"])
        print("Answer F1:", round(result["answer_f1"], 4))

        results.append(result)

        current_em = sum(r["exact_match"] for r in results)
        current_f1 = sum(r["answer_f1"] for r in results)
        data = {
            "model": LLM_NAME,
            "retriever": MODEL_NAME,
            "top_k": TOP_K,
            "final_k": FINAL_K,
            "iterations": ITERATIONS,
            "embed_batch_size": EMBED_BATCH_SIZE,
            "workers": WORKERS,
            "retrieval_rounds": ITERATIONS,
            "retrieval_strategy": "2-hop_iterative_contriever_query_reformulation",
            "questions_evaluated": len(results),
            "exact_match_accuracy": current_em / len(results),
            "average_answer_f1": current_f1 / len(results),
            "results": results,
        }
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

correct = sum(r["exact_match"] for r in results)
average_em = correct / len(results) if results else 0.0
average_f1 = (
    sum(r["answer_f1"] for r in results) / len(results)
    if results else 0.0
)

print("\n====================================")
print("ITERATIVE RETRIEVAL BASELINE")
print("====================================")
print("Questions evaluated:", len(results))
print("Exact matches:", correct)
print("Exact Match Accuracy:", round(average_em * 100, 2), "%")
print("Average Answer F1:", round(average_f1, 4))
print("Average Answer F1 (%):", round(average_f1 * 100, 2), "%")
print("Results saved to:", output_file)
