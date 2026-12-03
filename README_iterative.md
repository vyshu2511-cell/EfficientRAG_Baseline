Iterative Multi-Hop RAG with Query Reformulation

1. Run Llama 3 (8B) — 2-Hop Iterative Retrieval

python run_iterative_r10.py \
  --num-questions 2556 \
  --top-k 10 \
  --iterations 2 \
  --final-k 8 \
  --embed-batch-size 32 \
  --workers 2 \
  --llm-model llama3:8b

2. Run Llama 3.2 (3B) — 2-Hop Iterative Retrieval


python run_iterative_r10.py \
  --num-questions 2556 \
  --top-k 10 \
  --iterations 2 \
  --final-k 8 \
  --embed-batch-size 32 \
  --workers 2 \
  --llm-model llama3.2:latest

