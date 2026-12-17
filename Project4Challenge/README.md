# Project 4 Challenge: Fine-Tuning an Embedding Model for Retrieval (Matryoshka)

Mohammad fine-tuned the `BAAI/bge-base-en-v1.5` embedding model on financial question and context pairs to improve retrieval for RAG. He used Matryoshka Representation Learning so the same model works at several embedding sizes (768 down to 64 dimensions), and measured the gain against the pre-trained baseline.

Notebook: [`embedding_finetuning.ipynb`](embedding_finetuning.ipynb)

## Dataset

- `virattt/financial-qa-10K` from the Hugging Face Hub: 7,000 rows with `question`, `answer`, `context`, `ticker` and `filing` columns, drawn from company 10-K filings.
- Columns renamed to `anchor` (question) and `positive` (context), with an `id` column added.
- Split 90/10 (`seed=42`): 6,300 training pairs and 700 test pairs.
- Evaluation corpus: all 7,000 contexts. Queries: the 700 test questions, each with one relevant context.

## Approach

| Part | Choice |
|---|---|
| Base model | `BAAI/bge-base-en-v1.5` (768 dimensions) |
| Loss | `MultipleNegativesRankingLoss` (in-batch negatives) wrapped in `MatryoshkaLoss` |
| Matryoshka dimensions | 768, 512, 256, 128, 64 |
| Evaluation | `InformationRetrievalEvaluator` per dimension (cosine similarity), combined with `SequentialEvaluator`; main metric NDCG@10 |
| Training | 4 epochs, batch size 32, gradient accumulation 16 (effective batch 512), learning rate 2e-5, cosine schedule, 10% warmup, fp16, no-duplicates batch sampler |
| Model selection | Best checkpoint by NDCG@10 at 128 dimensions |
| Hardware | Tesla T4 GPU (Colab) |

## Results

NDCG@10 on the 700 test queries, from the notebook output:

| Dimension | Baseline | Fine-tuned | Improvement |
|---|---|---|---|
| 768 | 0.7443 | 0.8066 | 8.37% |
| 512 | 0.7375 | 0.8028 | 8.86% |
| 256 | 0.7301 | 0.7988 | 9.42% |
| 128 | 0.6966 | 0.7892 | 13.30% |
| 64 | 0.6351 | 0.7595 | 19.58% |

Other numbers printed by the notebook:

- Average improvement across all dimensions: 11.90%.
- The fine-tuned model at 128 dimensions keeps 97.85% of its own 768-dimension score with 6x less storage.
- The fine-tuned 128-dimension model scores 6.04% higher than the baseline at full 768 dimensions. The fine-tuned 64-dimension model scores 2.04% higher than the baseline at 768.

**Tools:** Python, PyTorch, sentence-transformers (v3+), Hugging Face Datasets and Transformers, pandas.
