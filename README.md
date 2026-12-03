# EfficientRAG_Baseline
NLP Multi-Hop RAG Question Answering Project

llama3-8b, top-K 10, 98 questions, EM and F1 score
98 60.2 62.98

To run command llama3:8b
OLLAMA_NUM_PARALLEL=2 \
python run_direct_r10_prompt_v3.py \
  --num-questions 2556 \
  --top-k 10 \
  --embed-batch-size 32 \
  --workers 2 \
  --llm-model llama3:8b

Add `--faithfulness-check` to either run command to ask the selected Ollama model
to break each generated answer into factual claims and score the fraction
supported by the retrieved context. The check makes an additional model request
per answer; results include each claim, its supporting evidence, and the mean
faithfulness score. Answers with no factual claims (such as an abstention) have
no per-answer score and are excluded from the mean. Existing saved answers are
also scored when resuming with this option.

To score an existing result JSON without rerunning answer generation:

```bash
python faithfulness.py processed/your_results.json
```

The judge model defaults to the model recorded in the result file. The enriched
JSON is written under `faithfulness_check/`; use `--model`, `--chunks`, or
`--output-dir` to override the judge model, source chunk file, or destination.

## Local HHEM faithfulness evaluation

Run the non-generative HHEM evaluator on the same saved answers and retrieved
contexts:

```bash
python faithfulness_hhem.py processed/your_results.json
```

It writes a separate enriched file under `faithfulness_hhem/`. The evaluator
uses `vectara/hallucination_evaluation_model` locally through Transformers and
PyTorch, splits answers into sentence-level claims without an LLM, combines all
retrieved passages into each premise for multi-hop scoring, and batches claim
inference. It keeps the raw per-claim scores and retrieved chunk references.
HHEM 2.1-Open supports long contexts; the evaluator does not truncate retrieved
passages. The first run downloads the model from Hugging Face. PyTorch and
Transformers are already listed in `requirements.txt`; no sentence-segmentation
package is needed.

An optional `--threshold 0.8` adds a configurable per-claim threshold result;
it does not alter the raw score or impose a default pass/fail cutoff. Use
`--device cpu`, `--device cuda`, or `--device mps` to override automatic device
selection. Run `eval.py` on the enriched file to report `faithfulness_hhem`
alongside the existing metrics. Run both evaluators on the same input (or feed
one enriched output to the other) to compare them against identical answers
and retrieved contexts. `evidence_refs` lists every retrieved passage included
in the premise; HHEM does not provide token-level evidence attributions. No
Ollama or other generative model is called. To report both faithfulness metrics
together:

```bash
python faithfulness.py processed/your_results.json
python faithfulness_hhem.py faithfulness_check/your_results_faithfulness.json
python eval.py faithfulness_hhem/your_results_faithfulness_hhem.json
```

On Apple MPS, HHEM uses single-item batches to limit memory use and retries on
CPU if a GPU out-of-memory error is raised. Use `--device cpu` to force CPU
execution.

Each result includes a structure like:

```json
{
  "faithfulness_hhem": {
    "status": "scored",
    "overall_score": 0.91,
    "threshold": null,
    "claims": [
      {
        "claim": "The person was born in Germany.",
        "score": 0.91,
        "status": "scored",
        "evidence_refs": [
          {"chunk_index": 14, "title": "Biography"},
          {"chunk_index": 29, "title": "Geography"}
        ]
      }
    ]
  }
}
```

Run llama3.2 
OLLAMA_NUM_PARALLEL=2 \
python run_direct_r10_prompt_v3.py \
  --num-questions 2556 \
  --top-k 10 \
  --embed-batch-size 32 \
  --workers 2 \
  --llm-model llama3.2:latest \
  --num-context 4096 \
  --num-predict 64