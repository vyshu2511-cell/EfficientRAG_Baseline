# Integrated Multi-hop RAG workflow

This folder contains the integration layer for the two project branches:

- Reranking/base branch: `llama_3.2`
- Iterative retrieval branch: `iterative-retrieval`

The recommended starting point is **`llama_3.2`** because it already contains the project's `reranker.py` and `faithfulness_hhem.py` modules. The integration runner adds the two-hop controller and the DeBERTa-driven query reformulation stage.

Source revisions inspected: `llama_3.2` at `bbd988b4a05cc252e4628f98c55bc7017073887f`; `iterative-retrieval` at `7f2ff65db1dedfdabb254c7270d816679bd01f5f`.

## End-to-end flow

1. **Hop 1 — dense retrieval:** encode the original question with `facebook/contriever-msmarco` and retrieve the top 10 chunks from the saved embedding matrix using dot-product similarity.
2. **DeBERTa query reformulation:** use `microsoft/deberta-v3-base` to encode the original question and sentences extracted from Hop-1 chunks. Mean-pooled contextual representations rank evidence sentences by semantic similarity, with a small novelty term favoring facts not already stated in the question. From the best sentences across distinct source articles, token-level DeBERTa representations identify salient terms that are absent from the original query. The runner appends up to eight selected terms to the original question to form the Hop-2 query.
3. **Hop 2 — dense retrieval:** encode the DeBERTa-reformulated query with Contriever and retrieve up to 15 additional candidates.
4. **Merge and deduplicate:** combine both candidate sets by stable `chunk_index`, keeping hop provenance and both dense scores. This is ordinary ID-based deduplication; it is **not** Reciprocal Rank Fusion.
5. **Cross-encoder reranking:** score every unique candidate against the **original question** using `cross-encoder/ms-marco-MiniLM-L-6-v2`. Preserve the dense scores and reranker score.
6. **Answer generation:** send the top 8 reranked chunks to Llama 3 8B through Ollama. The prompt requires a short answer grounded only in retrieved evidence and an `Insufficient information.` abstention when evidence is inadequate. **Ollama is not used for query reformulation.**
7. **Evaluation:** compute Exact Match and Answer F1 over all evaluated questions. Compute Precision@K, Recall@K, MRR and complete-evidence rate over answerable questions only, using the project's article-title matching convention. Also report the abstention rate on null/unanswerable questions and accuracy/F1 by question type.
8. **Faithfulness:** by default, run the local Vectara HHEM evaluator against the final answer and the final retrieved context. The HHEM support score is a model-based signal, **not** a calibrated probability or a guarantee of correctness.

### What “DeBERTa query reformulation” means in this implementation

`microsoft/deberta-v3-base` is an encoder, not an autoregressive text-generation model. The implementation therefore uses it for the actual evidence analysis and term selection rather than claiming that the base encoder generates free-form text:

- Split the first-hop chunks into bounded sentence candidates, retaining article titles.
- Encode the question and candidates with DeBERTa in bounded batches and mean-pool the last hidden states using the attention mask.
- Rank candidates using `0.80 × DeBERTa cosine similarity + 0.20 × query-term novelty`.
- Select up to three high-scoring sentences from distinct article titles.
- Use token-level DeBERTa contextual vectors to score candidate words against the question vector; select up to eight salient terms not already present in the question.
- Append those terms to the original question to create a focused, self-contained second-hop search query.

The trace saved for each question records the selected sentences, their DeBERTa scores, the added terms, and whether a fallback was needed. This is an **encoder-based extractive query-expansion method**, not a fine-tuned generative query-rewriter. It deliberately does not use an LLM call in the reformulation stage. The model is not fine-tuned on this dataset, so the query-reformulation stage must be evaluated empirically rather than assumed to improve retrieval.

### Model/configuration choices

| Component | Default |
|---|---|
| Dataset artifacts | `processed/questions.jsonl`, `processed/chunks.jsonl` |
| Passage/query retriever | `facebook/contriever-msmarco` |
| Dense similarity | NumPy dot product against `processed/contriever_embeddings.npy` |
| Hop 1 | 10 chunks |
| Query reformulator | `microsoft/deberta-v3-base` |
| Reformulation method | DeBERTa sentence ranking + contextual token salience + extractive term expansion |
| Hop 2 | 15 chunks |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Final context | 8 chunks |
| Answer generator | Llama 3 8B via Ollama (`llama3:8b`) |
| Faithfulness | `vectara/hallucination_evaluation_model` (HHEM) |

## 1. Set up the source repository

Use the `llama_3.2` branch as the base so the existing reranker and HHEM modules are available:

```bash
git clone --branch llama_3.2 https://github.com/vyshu2511-cell/EfficientRAG_Baseline.git
cd EfficientRAG_Baseline
```

Copy these integration files into the repository root, preserving the `tests/` folder:

- `run_integrated_rag.py`
- `eval_integrated.py`
- `tests/test_deberta_reformulator.py`

The branch must already contain:

- `reranker.py`
- `faithfulness_hhem.py`
- `processed/questions.jsonl`
- `processed/chunks.jsonl`
- `processed/contriever_embeddings.npy`

Keep `chunks.jsonl` and `contriever_embeddings.npy` from the **same branch/checkpoint**. The runner validates their row counts to help detect mismatched artifacts.

## 2. Install dependencies and start Ollama

Use Python 3.10 or later. In a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -r requirements-integrated.txt
```

Install/run Ollama separately, then pull the model used by the project:

```bash
ollama pull llama3:8b
ollama serve
```

The first run downloads Contriever, DeBERTa-v3-base, MiniLM cross-encoder, and HHEM weights from Hugging Face. Ensure the machine has enough RAM/VRAM and network access for those initial downloads. The DeBERTa tokenizer requires `sentencepiece`, included in `requirements-integrated.txt`. PyTorch 2.6 or later is required to safely load the published model checkpoints (CVE-2025-32434); do not bypass Transformers' version check. CPU execution is supported but may be slow. On Apple Silicon, use a native `arm64` Python interpreter rather than an `x86_64` interpreter running under Rosetta.

## 3. Smoke test

Start with a small run to validate the local model stack and Ollama connection:

```bash
python run_integrated_rag.py \
  --num-questions 5 \
  --hop1-k 10 \
  --hop2-k 15 \
  --final-k 8 \
  --reformulator-model microsoft/deberta-v3-base \
  --llm-model llama3:8b
```

The script checkpoints the result JSON after each question. Re-running the same command resumes from completed question numbers, provided the configuration matches.

## 4. Full dataset run

After the smoke test succeeds:

```bash
python run_integrated_rag.py \
  --num-questions 2556 \
  --hop1-k 10 \
  --hop2-k 15 \
  --final-k 8 \
  --reformulator-model microsoft/deberta-v3-base \
  --llm-model llama3:8b
```

For a selected contiguous range, use `--question-start` together with `--num-questions`, for example:

```bash
python run_integrated_rag.py --question-start 101 --num-questions 100
```

Optional settings include `--device cpu|cuda|mps`, `--reformulator-batch-size` (default 16), `--reformulator-max-length` (default 192), `--rerank-batch-size`, `--hhem-device`, `--hhem-batch-size`, and `--hhem-threshold`. The threshold is only a descriptive per-claim label; raw HHEM scores are retained. Use `--skip-hhem` to run retrieval/answer evaluation without loading HHEM.

## 5. Outputs

The runner writes:

- `processed/integrated_..._results_....json` — per-question question ID, generated follow-up query, DeBERTa reformulation trace (selected evidence sentences, similarity scores and added terms), hop candidate IDs, deduplicated count, reranked final chunks (with dense and cross-encoder scores), generated answer, EM and F1.
- `processed/faithfulness_hhem/<result-name>_hhem.json` — the same outputs plus sentence-level HHEM scores and evidence references.
- `processed/<result-name>_metrics.json` — aggregate and per-question metrics, complete-evidence rate, null-question abstention, and question-type breakdown.

The compact retrieved-chunk records retain `chunk_index` so HHEM can restore passage text from the matching `processed/chunks.jsonl` file.

You can recalculate metrics from a saved prediction file without rerunning the models:

```bash
python eval_integrated.py processed/integrated_..._results_....json \
  --questions processed/questions.jsonl
```

## 6. Tests and validation

Run lightweight query-reformulation/evaluation tests:

```bash
python -m unittest discover -s tests -v
python -m py_compile run_integrated_rag.py eval_integrated.py
```

These tests use a mocked DeBERTa interface to validate sentence selection, term extraction and query construction without downloading model weights. They do not substitute for the model-backed smoke test, which requires the dataset artifacts, installed Transformers/PyTorch stack, downloaded model weights, and a running Ollama server.

## Notes on metric interpretation

- EM and Answer F1 are calculated across all evaluated questions, including null questions.
- Retrieval metrics are averaged only over questions with at least one annotated evidence title.
- Precision counts relevant retrieved chunks divided by retrieved chunks. Recall counts unique gold article titles found divided by unique gold titles. MRR is the reciprocal rank of the first retrieved chunk whose title matches a gold title. Complete evidence means that every unique gold title was retrieved.
- These retrieval statistics use the project's article-title matching proxy. A title match does not prove that an individual chunk contains the exact supporting fact.
- HHEM score estimates context support; it is not a factuality guarantee and must be interpreted separately from EM/F1.
- A combined-system score must be generated by running this integrated implementation. Do not construct a combined score by combining the separate iterative-only and reranker-only results.
