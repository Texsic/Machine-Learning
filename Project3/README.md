# Project 3: RAG Chatbot over a Company IT Handbook

Mohammad built a retrieval-augmented generation (RAG) chatbot that answers questions about a PDF. He wrote a small in-memory vector database, a PDF chunking pipeline and the question-answering function that feeds retrieved text to a language model.

Notebook: [`rag_chatbot.ipynb`](rag_chatbot.ipynb)

## Data

- [`TechNova_IT_Handbook.pdf`](TechNova_IT_Handbook.pdf): a 21-page IT handbook for "TechNova Systems", a fictional company. It covers identity and access, devices, networking and VPN, collaboration tools, data handling, security and incident response, support processes and troubleshooting.

## Approach and models

| Part | Choice |
|---|---|
| Embedding model | `all-MiniLM-L12-v2` (SentenceTransformers, 384 dimensions) |
| Language model | `google/flan-t5-base` through a Hugging Face `text2text-generation` pipeline |
| Similarity | Euclidean distance converted to a score with `1 / (1 + distance)` |
| Chunking | 500 characters per chunk with 50 characters of overlap, tagged with the page number |
| Retrieval | Top 3 chunks per question |

## Results

From the notebook output:

- The PDF was processed into 40 chunks from 21 pages.
- On the small four-sentence test database, the query "What is ML?" returned "Machine learning involves training models on data." first (similarity 0.4539).
- Sample answers from the chatbot:

| Question | Answer from the notebook |
|---|---|
| What is the password policy? | "No reuse of last 10 passwords; rotate every 365 days." |
| How do I report a security incident? | "Report to phishing@technova.com" |
| What are the remote work guidelines? | "[iii]" |

The first two answers match text in the handbook. The third shows a limit of this simple setup (small model, Euclidean retrieval, fixed-size character chunks): the handbook has a Remote Work section, but the bot returned a fragment instead of an answer.

**Tools:** Python, sentence-transformers, Hugging Face Transformers, pypdf, NumPy, tqdm, huggingface_hub.
